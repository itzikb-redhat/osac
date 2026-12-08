"""E2E test for the CSP-managed storage tier lifecycle.

Creates two StorageTiers on a given CSP-managed StorageBackend, applies the
corresponding csp-managed StorageClasses, then onboards a tenant the way the
platform does: a Tenants/Create on the private API, a Keycloak user
provisioned in the tenant's organization, and that user's identity for every
public-API call. The test waits for the tenant's StorageReady condition with
both tiers resolved to their StorageClasses, then boots a ComputeInstance as
the tenant: no project and no explicit network attachment, so the VM runs on
the tenant's default networking in the tenant's own namespace, with a 10 GiB
boot disk on the first tier and a 1 GiB additional disk on the second.
Inside the guest the additional disk is mounted at /data, files are written
to /home/hello1.txt and /data/hello2.txt and read back. Deleting the tiers
must remove them from the catalog and from the Tenant's resolved storage
while the admin-owned StorageClasses stay in place: OSAC only reads
csp-managed StorageClasses, it never owns or deletes them.

The test creates its own StorageBackend; its provider comes from
OSAC_CSP_STORAGE_PROVIDER (e.g. "netapp" or "vast"), and the test is skipped
when it is not set. Its ownership comes from OSAC_CSP_STORAGE_BACKEND_OWNERSHIP
("csp" by default, "osac" for the upcoming OSAC-managed NetApp support). The
admin-owned StorageClasses the test applies must actually bind volumes (e.g.
through real Trident storage for "netapp"): the provisioner defaults to the
per-provider CSI driver ("csi.trident.netapp.io" for netapp, override with
OSAC_CSP_STORAGE_SC_PROVISIONER) and the parameters follow the NetApp
contract — fsType from OSAC_CSP_STORAGE_FS_TYPE (default ext4), plus an
optional OSAC_CSP_STORAGE_BACKEND_TYPE that selects the TridentBackendConfig's
pool (e.g. "ontap-san") when the lab needs explicit selection.
"""

from __future__ import annotations

import logging
import math
import shlex
import subprocess
import textwrap
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.core.grpc_client import PRIVATE_API, GRPCClient
from tests.e2e.core.helpers import (
    unique_name,
    wait_for_cr,
    wait_for_deletion,
    wait_for_provision,
    wait_for_tenant_condition,
    wait_for_tenant_deletion,
)
from tests.e2e.core.k8s_client import K8sClient
from tests.e2e.core.keycloak import get_jwt
from tests.e2e.core.keycloak_admin import (
    delete_user_by_username,
    get_admin_token,
    provision_organization_password_user,
    wait_for_organization,
)
from tests.e2e.core.osac_cli import OsacCLI
from tests.e2e.core.runner import env, poll_until
from tests.e2e.core.wait_kinds import WaitResourceKind
from tests.e2e.networking.vmaas import guest_ssh
from tests.e2e.vmaas.conftest import DEFAULT_DISK_IMAGE_SOURCE_REF

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.sanity

# The storage controller resolves csp-managed tiers to StorageClasses labeled
# osac.openshift.io/tenant=csp-managed and osac.openshift.io/storage-tier=<tier>
# (see getCSPStorageClasses in the operator). OSAC never reads the provisioner
# or the parameters, but the VM's disks bind real volumes through this class,
# so they follow the documented NetApp contract (guides/csp-managed-netapp:
# csi.trident.netapp.io + fsType, plus the tier's pool when the lab needs one).
_CSP_SC_MANIFEST = textwrap.dedent("""\
    apiVersion: storage.k8s.io/v1
    kind: StorageClass
    metadata:
      name: {name}
      labels:
        osac.openshift.io/tenant: csp-managed
        osac.openshift.io/storage-tier: {tier}
    provisioner: {provisioner}
    parameters:
{parameters}
    reclaimPolicy: Delete
    volumeBindingMode: Immediate
""")

# The provisioner of the admin-owned StorageClasses: overridable per
# environment because other providers (e.g. "vast") drive other CSI drivers.
_DEFAULT_SC_PROVISIONERS: dict[str, str] = {"netapp": "csi.trident.netapp.io"}


def _sc_manifest(provider: str) -> str:
    """The StorageClass manifest with the lab's provisioner and parameters filled in.

    OSAC_CSP_STORAGE_SC_PROVISIONER overrides the per-provider default.
    OSAC_CSP_STORAGE_FS_TYPE (default ext4) is required by the NetApp contract;
    OSAC_CSP_STORAGE_BACKEND_TYPE optionally selects the TridentBackendConfig's
    pool (e.g. "ontap-san") when the lab needs explicit selection.
    """
    provisioner = env("OSAC_CSP_STORAGE_SC_PROVISIONER", _DEFAULT_SC_PROVISIONERS.get(provider, "netapp.csi.trident"))
    parameters = [f"      fsType: {env('OSAC_CSP_STORAGE_FS_TYPE', 'ext4')}"]
    backend_type = env("OSAC_CSP_STORAGE_BACKEND_TYPE", "")
    if backend_type:
        parameters.append(f"      backendType: {backend_type}")
    return _CSP_SC_MANIFEST.replace("{parameters}", "\n".join(parameters)).replace("{provisioner}", provisioner)


# Both polls budget several catalog-sync cycles: the operator refreshes its
# StorageTier catalog at StatusPollInterval (30s by default) before the Tenant
# is reconciled again. Tenant onboarding and default networking are retried on
# the same cadence.
_POLL_RETRIES = 60
_POLL_DELAY = 5

_BOOT_DISK_GIB = 10
_ADDITIONAL_DISK_GIB = 1
_GIB = 1024**3
_GUEST_CMD_TIMEOUT = 60


@pytest.fixture()
def storage_backend_id(private_grpc: GRPCClient) -> Iterator[str]:
    """Identifier of the StorageBackend the test anchors its tiers on.

    The backend is created and deleted by the fixture itself. Its provider
    comes from OSAC_CSP_STORAGE_PROVIDER (e.g. "netapp" or "vast"); the test
    is skipped when it is not set. Its ownership comes from
    OSAC_CSP_STORAGE_BACKEND_OWNERSHIP: "csp" (default) creates a CSP-managed
    backend and needs neither endpoint nor credentials, while "osac" creates
    an OSAC-managed backend that takes its management endpoint and credentials
    from OSAC_CSP_STORAGE_ENDPOINT, OSAC_CSP_STORAGE_USERNAME and
    OSAC_CSP_STORAGE_PASSWORD. The API requires an endpoint for OSAC-managed
    backends, and credentials for every provider except VAST NFS.

    The "osac" mode exists for the upcoming OSAC-managed NetApp support; until
    it lands the API rejects OSAC-managed NetApp creation. The lifecycle this
    test asserts is CSP-managed-specific (labeled StorageClass resolution and
    admin-owned StorageClass survival), so OSAC-managed coverage will need its
    own flow assertions when that support arrives.
    """
    provider = env("OSAC_CSP_STORAGE_PROVIDER", "")
    if not provider:
        pytest.skip("OSAC_CSP_STORAGE_PROVIDER is not set; no storage provider to create a backend from")
    ownership = env("OSAC_CSP_STORAGE_BACKEND_OWNERSHIP", "csp")
    if ownership not in ("csp", "osac"):
        pytest.fail(f"OSAC_CSP_STORAGE_BACKEND_OWNERSHIP must be 'csp' or 'osac', got {ownership!r}")
    endpoint = env("OSAC_CSP_STORAGE_ENDPOINT", "")
    if ownership == "osac" and not endpoint:
        pytest.skip("OSAC_CSP_STORAGE_BACKEND_OWNERSHIP=osac requires OSAC_CSP_STORAGE_ENDPOINT")
    backend_id = private_grpc.create_storage_backend(
        name=unique_name(f"e2e-{ownership}-backend"),
        provider=provider,
        csp_managed=ownership == "csp",
        endpoint=endpoint,
        username=env("OSAC_CSP_STORAGE_USERNAME", ""),
        password=env("OSAC_CSP_STORAGE_PASSWORD", ""),
    )
    try:
        yield backend_id
    finally:
        # Runs after the test deleted its tiers: a backend referenced by a
        # tier cannot be deleted. A failure here logs a warning and never
        # masks the test result.
        try:
            private_grpc.delete_storage_backend(backend_id=backend_id)
        except Exception:
            logger.warning("StorageBackend %s cleanup failed", backend_id, exc_info=True)


@dataclass(frozen=True)
class TenantPersona:
    """A freshly onboarded tenant and the identity the test acts as.

    The tenant is created on the private API, its Keycloak organization user
    is provisioned the same way the tenant-onboarding regression test does,
    and both the public-API client and the CLI authenticate as that user. The
    DiskImage is tenant-scoped, so it is created by the tenant's own identity.
    """

    name: str
    tenant_id: str
    user: str
    cli: OsacCLI
    grpc: GRPCClient
    disk_image_name: str
    disk_image_id: str


def _jwt_token_script(*, keycloak_url: str, realm: str, client_id: str, username: str, password: str) -> str:
    """Shell one-liner whose stdout is the user's JWT (same contract as the session CLI fixture)."""
    return (
        f"curl -sk -X POST {keycloak_url}/realms/{realm}/protocol/openid-connect/token"
        f" -d grant_type=password -d client_id={client_id}"
        f" -d username={username} -d password={password} -d 'scope=openid organization'"
        " | python3 -c \"import sys,json;print(json.load(sys.stdin)['access_token'])\""
    )


def _tenant_status(private_grpc: GRPCClient, tenant_id: str) -> dict[str, Any]:
    response = private_grpc.call(service=f"{PRIVATE_API}.Tenants/Get", data={"id": tenant_id})
    object_ = response.get("object", {})
    status = object_.get("status", {})
    return status if isinstance(status, dict) else {}


def _default_networking_ready(private_grpc: GRPCClient, tenant_id: str) -> bool:
    """Whether the tenant's DEFAULT_NETWORKING_READY condition is True.

    The tenant reconciler reports this condition once the tenant's default
    VirtualNetwork, Subnet and SecurityGroup are READY (plus the default
    NATGateway when provider networking is enabled); it is True with reason
    ProvisioningDisabled when the deployment runs without provider networking.
    """
    for condition in _tenant_status(private_grpc, tenant_id).get("conditions", []):
        if str(condition.get("type", "")).endswith("DEFAULT_NETWORKING_READY"):
            return str(condition.get("status", "")) in ("CONDITION_STATUS_TRUE", "True")
    return False


@pytest.fixture()
def csp_vm_tenant(
    private_grpc: GRPCClient,
    k8s_hub_client: K8sClient,
    fulfillment_address: str,
    keycloak_url: str,
    keycloak_realm: str,
    keycloak_client_id: str,
    keycloak_admin_password: str,
    jwt_password: str,
) -> Iterator[TenantPersona]:
    """Onboard a fresh tenant and act as it: the same flow as tenant onboarding.

    Mirrors tests/e2e/regression/test_tenant_onboarding.py: Tenants/Create on
    the private API, wait for TENANT_STATE_SYNCED, provision a password user
    in the tenant's Keycloak organization, then wait for the platform-ensured
    default networking. Every resource the test creates afterwards — SSH key
    Secret, DiskImage, ComputeInstance — goes through public-API clients that
    authenticate as that user, so the VM itself belongs to the new tenant and
    lands in its own namespace on its default networking.

    Teardown removes the DiskImage, deletes the tenant on the private API —
    the platform's tenant deletion removes the projected Tenant CR, the tenant
    namespace, the Keycloak organization and its users — and only then removes
    the provisioned Keycloak user as a leak fallback.
    """
    tenant_name = unique_name("e2e-csp-tenant")
    user = unique_name("e2e-csp-user")
    create_response = private_grpc.call(
        service=f"{PRIVATE_API}.Tenants/Create", data={"object": {"metadata": {"name": tenant_name}}}
    )
    tenant_id: str = create_response["object"]["id"]
    print(f"\nTenant {tenant_name} created")

    tenant_cli: OsacCLI | None = None
    tenant_grpc: GRPCClient | None = None
    disk_image_id: str | None = None
    user_provisioned = False
    try:
        poll_until(
            fn=lambda: _tenant_status(private_grpc, tenant_id).get("state", ""),
            until=lambda state: state == "TENANT_STATE_SYNCED",
            retries=_POLL_RETRIES,
            delay=_POLL_DELAY,
            description=f"tenant {tenant_name} SYNCED",
            resource_kind=WaitResourceKind.TENANT,
            resource_id=tenant_name,
        )

        # The Keycloak organization is created during the IDP sync; the user is
        # provisioned into it so public-API password logins carry the tenant.
        admin_token = get_admin_token(keycloak_url=keycloak_url, username="admin", password=keycloak_admin_password)
        org_id = wait_for_organization(
            keycloak_url=keycloak_url, admin_token=admin_token, org_name=tenant_name, timeout_seconds=120
        )
        provision_organization_password_user(
            keycloak_url=keycloak_url,
            admin_token=admin_token,
            org_id=org_id,
            org_name=tenant_name,
            username=user,
            password=jwt_password,
        )
        user_provisioned = True

        tenant_cli = OsacCLI(
            binary=env("OSAC_CLI_PATH", "osac"),
            address=f"https://{fulfillment_address.rsplit(':', 1)[0]}",
            token_script=_jwt_token_script(
                keycloak_url=keycloak_url,
                realm=keycloak_realm,
                client_id=keycloak_client_id,
                username=user,
                password=jwt_password,
            ),
            namespace=k8s_hub_client.namespace,
        )
        tenant_grpc = GRPCClient(
            address=fulfillment_address,
            token_factory=lambda: get_jwt(
                keycloak_url=keycloak_url,
                realm=keycloak_realm,
                client_id=keycloak_client_id,
                username=user,
                password=jwt_password,
            ),
        )

        # Default networking is ensured for a synced tenant; the ComputeInstance
        # below is created without an attachment and consumes it.
        poll_until(
            fn=lambda: _default_networking_ready(private_grpc, tenant_id),
            until=lambda ready: ready is True,
            retries=_POLL_RETRIES,
            delay=_POLL_DELAY,
            description=f"tenant {tenant_name} DEFAULT_NETWORKING_READY",
            resource_kind=WaitResourceKind.TENANT,
            resource_id=tenant_name,
        )

        # DiskImages are tenant-scoped public-API resources, so the tenant owns
        # its own image; the shared instance types and VM templates are catalog
        # objects every tenant can consume.
        disk_image_name = unique_name("e2e-csp-di")
        disk_image_id = tenant_grpc.create_disk_image(source_ref=DEFAULT_DISK_IMAGE_SOURCE_REF, name=disk_image_name)

        yield TenantPersona(
            name=tenant_name,
            tenant_id=tenant_id,
            user=user,
            cli=tenant_cli,
            grpc=tenant_grpc,
            disk_image_name=disk_image_name,
            disk_image_id=disk_image_id,
        )
    finally:
        if tenant_cli is not None:
            tenant_cli.close()
        if disk_image_id is not None and tenant_grpc is not None:
            try:
                tenant_grpc.delete_disk_image(disk_image_id=disk_image_id)
            except Exception:
                logger.warning("DiskImage %s cleanup failed", disk_image_id, exc_info=True)
        # The tenant deletion runs BEFORE the Keycloak user deletion: the
        # platform's delete cascade removes the tenant's IDP users itself, and
        # its user reconciler wedges when the Keycloak user is already gone —
        # the IDP delete treats 404 as an error, the user record never
        # archives, and the tenant deletion blocks on pending users forever.
        try:
            private_grpc.call(service=f"{PRIVATE_API}.Tenants/Delete", data={"id": tenant_id})
        except Exception:
            logger.warning("Tenant %s deletion failed", tenant_name, exc_info=True)
        try:
            wait_for_tenant_deletion(k8s=k8s_hub_client, name=tenant_name)
        except Exception:
            logger.warning("Tenant CR %s still present after tenant deletion", tenant_name, exc_info=True)
        # Leak fallback only: the cascade above should already have removed the
        # organization user. delete_user_by_username is a no-op when it is gone.
        if user_provisioned:
            try:
                admin_token = get_admin_token(
                    keycloak_url=keycloak_url, username="admin", password=keycloak_admin_password
                )
                delete_user_by_username(keycloak_url=keycloak_url, admin_token=admin_token, username=user)
            except Exception:
                logger.warning("Keycloak user %s cleanup failed", user, exc_info=True)


def test_csp_storage_tier_delete_keeps_storage_classes(
    storage_backend_id: str,
    csp_vm_tenant: TenantPersona,
    k8s_hub_client: K8sClient,
    private_grpc: GRPCClient,
    vm_template: str,
    default_instance_type: str,
    tmp_path: Path,
) -> None:
    """CSP-managed tiers resolve for a new tenant, boot a VM as it, and tier deletion keeps StorageClasses."""
    tenant = csp_vm_tenant
    tenant_name = tenant.name
    tier_names: list[str] = [unique_name("e2e-csp-tier-gold"), unique_name("e2e-csp-tier-silver")]
    sc_names: list[str] = [f"{tier}-sc" for tier in tier_names]

    tier_ids: list[str] = []
    ci_uuid: str | None = None
    ci_name: str | None = None
    vm_namespace: str | None = None
    key_secret: str | None = None
    try:
        # Catalog side: two tiers on the given CSP-managed backend. The helper
        # also makes each tier's storage.<name>.gib quota dimension quotable.
        tier_ids = [private_grpc.create_storage_tier(name=tier, backend_id=storage_backend_id) for tier in tier_names]

        # Cluster side: the admin-owned StorageClasses the tiers resolve to.
        sc_template = _sc_manifest(env("OSAC_CSP_STORAGE_PROVIDER", ""))
        for sc_name, tier in zip(sc_names, tier_names, strict=True):
            k8s_hub_client.apply(manifest=sc_template.format(name=sc_name, tier=tier))

        # The tenant the fixture created projects to a hub Tenant CR with the
        # same name; wait for it to land before polling conditions, because
        # wait_for_tenant_condition treats a missing Tenant CR as a failure.
        poll_until(
            fn=lambda: k8s_hub_client.is_absent(resource="tenant", name=tenant_name),
            until=lambda absent: absent is False,
            retries=_POLL_RETRIES,
            delay=_POLL_DELAY,
            description=f"Tenant CR {tenant_name} projected to the hub",
            resource_kind=WaitResourceKind.TENANT,
            resource_id=tenant_name,
        )

        # StorageReady turns True when every csp-managed tier in the operator's
        # catalog snapshot resolves to exactly one labeled StorageClass. The
        # snapshot lags tier creation (catalog sync, StatusPollInterval 30s by
        # default), and on an environment with pre-existing csp-managed tiers
        # the condition can already be True before these tiers are visible —
        # so the condition alone cannot prove these tiers resolved. Poll the
        # Tenant's resolved storage for the exact tier-to-StorageClass mapping.
        wait_for_tenant_condition(k8s=k8s_hub_client, name=tenant_name, condition_type="StorageReady")
        poll_until(
            fn=lambda: {
                sc.get("tier", ""): sc.get("name", "")
                for sc in k8s_hub_client.get_tenant_storage_classes(name=tenant_name, checked=False)
            },
            until=lambda resolved: all(
                resolved.get(tier) == sc_name for tier, sc_name in zip(tier_names, sc_names, strict=True)
            ),
            retries=_POLL_RETRIES,
            delay=_POLL_DELAY,
            description=f"Tenant {tenant_name} resolves both csp-managed tiers to their StorageClasses",
            resource_kind=WaitResourceKind.TENANT,
            resource_id=tenant_name,
        )

        # A ComputeInstance proves the tiers carry real workloads — created by
        # the Tenant's own identity, so the VM runs in the tenant's namespace.
        # No explicit network attachment: the fulfillment API gives the
        # ComputeInstance the tenant's default networking (already waited for
        # in the fixture). Its 10 GiB boot disk comes from the first tier and
        # a 1 GiB additional disk from the second.
        key_dir = tmp_path / "ssh-key"
        key_dir.mkdir()
        identity_file = key_dir / "id_ed25519"
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-f", str(identity_file), "-N", "", "-C", "osac-csp-storage-test"],
            check=True,
            capture_output=True,
        )
        key_secret = unique_name("e2e-csp-vm-key")
        tenant.cli.create_secret(
            name=key_secret, secret_type="ssh-public-key", from_files={"public_key": f"{identity_file}.pub"}
        )

        ci_uuid = tenant.cli.create_compute_instance(
            name=unique_name("e2e-csp-vm"),
            template=vm_template,
            instance_type=default_instance_type,
            disk_image=tenant.disk_image_name,
            boot_disk_size=_BOOT_DISK_GIB,
            boot_disk_storage_tier=tier_names[0],
            additional_disks=[{"size_gib": _ADDITIONAL_DISK_GIB, "storage_tier": {"name": tier_names[1]}}],
            ssh_key=key_secret,
        )
        ci_name = wait_for_cr(k8s=k8s_hub_client, uuid=ci_uuid)
        wait_for_provision(k8s=k8s_hub_client, name=ci_name)
        vm_namespace = k8s_hub_client.get_compute_instance_vm_namespace(name=ci_name)

        # Deploys the SSH helper Pod in the VM namespace and waits for sshd.
        guest_ssh.wait_for_guest_ssh(vm_namespace=vm_namespace, vm_name=ci_name, identity_file=str(identity_file))

        # The additional disk is the only _ADDITIONAL_DISK_GIB block device;
        # the boot disk is _BOOT_DISK_GIB, so the sizes cannot be confused.
        device = _find_disk_device(
            vm_namespace=vm_namespace, vm_name=ci_name, identity_file=str(identity_file), size_gib=_ADDITIONAL_DISK_GIB
        )
        guest = partial(_guest_run, vm_namespace=vm_namespace, vm_name=ci_name, identity_file=str(identity_file))
        guest(f"sudo mkfs.ext4 -F -E nodiscard {shlex.quote(device)}")
        guest(f"sudo mkdir -p /data && sudo mount {shlex.quote(device)} /data")
        guest("sudo sh -c 'printf hello1 > /home/hello1.txt'")
        guest("sudo sh -c 'printf hello2 > /data/hello2.txt'")
        hello1 = guest("cat /home/hello1.txt")
        hello2 = guest("cat /data/hello2.txt")
        assert hello1.strip() == "hello1", f"/home/hello1.txt holds {hello1!r}, expected 'hello1'"
        assert hello2.strip() == "hello2", f"/data/hello2.txt holds {hello2!r}, expected 'hello2'"

        # The instance and its volumes go before the tiers do.
        tenant.cli.delete_compute_instance(uuid=ci_uuid)
        wait_for_deletion(k8s=k8s_hub_client, name=ci_name)
        guest_ssh.remove_helper(vm_namespace=vm_namespace)
        tenant.cli.delete_secret(name=key_secret)
        ci_uuid = None
        ci_name = None
        vm_namespace = None
        key_secret = None

        # Delete the tiers from the catalog; the Tenant stays onboarded.
        for tier_id in tier_ids:
            private_grpc.delete_storage_tier(tier_id=tier_id)
        tier_ids = []

        # The catalog no longer lists the tiers.
        for tier in tier_names:
            poll_until(
                fn=lambda tier=tier: private_grpc.call(
                    service=f"{PRIVATE_API}.StorageTiers/List", data={"filter": f'this.metadata.name == "{tier}"'}
                ).get("items"),
                until=lambda items: not items,
                retries=_POLL_RETRIES,
                delay=_POLL_DELAY,
                description=f"StorageTier {tier} removed from the catalog",
                resource_kind=WaitResourceKind.STORAGE_TIER,
                resource_id=tier,
            )

        # The storage controller picks the deletion up through its catalog
        # sync (StatusPollInterval, 30s by default) and the Tenant's resolved
        # storage drops the deleted tiers.
        poll_until(
            fn=lambda: {
                sc.get("tier", "") for sc in k8s_hub_client.get_tenant_storage_classes(name=tenant_name, checked=False)
            },
            until=lambda tiers: not (tiers & set(tier_names)),
            retries=_POLL_RETRIES,
            delay=_POLL_DELAY,
            description=f"Tenant {tenant_name} drops the deleted tiers from its resolved storage",
            resource_kind=WaitResourceKind.TENANT,
            resource_id=tenant_name,
        )

        # The admin-owned StorageClasses survive the tier deletion.
        for sc_name in sc_names:
            assert k8s_hub_client.is_present(resource="storageclass", name=sc_name), (
                f"StorageClass {sc_name} was deleted together with its storage tier"
            )
    finally:
        _cleanup(
            k8s=k8s_hub_client,
            cli=tenant.cli,
            private_grpc=private_grpc,
            sc_names=sc_names,
            tier_ids=tier_ids,
            ci_uuid=ci_uuid,
            ci_name=ci_name,
            vm_namespace=vm_namespace,
            key_secret=key_secret,
        )


def _guest_run(command: str, *, vm_namespace: str, vm_name: str, identity_file: str) -> str:
    """Run one command in the guest and return its output; a non-zero exit fails the test."""
    output, status = guest_ssh.ssh_guest_unchecked(
        vm_namespace=vm_namespace,
        vm_name=vm_name,
        identity_file=identity_file,
        command=command,
        timeout=_GUEST_CMD_TIMEOUT,
    )
    assert status == 0, f"guest command {command!r} failed with rc={status}: {output!r}"
    return output


def _find_disk_device(*, vm_namespace: str, vm_name: str, identity_file: str, size_gib: int) -> str:
    """Return the /dev path of the guest's only block device of about size_gib GiB."""
    output = _guest_run(
        vm_namespace=vm_namespace, vm_name=vm_name, identity_file=identity_file, command="lsblk -bdn -o NAME,SIZE,TYPE"
    )
    print(f"\nlsblk on {vm_namespace}/{vm_name}:\n{output}")
    matches: list[str] = []
    for line in output.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[2] != "disk":
            continue
        gib = int(parts[1]) / _GIB
        if math.ceil(gib) == size_gib and gib > size_gib / 2:
            matches.append(f"/dev/{parts[0]}")
    assert len(matches) == 1, f"expected exactly one ~{size_gib} GiB disk, found {matches} in:\n{output}"
    return matches[0]


def _cleanup(
    *,
    k8s: K8sClient,
    cli: OsacCLI,
    private_grpc: GRPCClient,
    sc_names: list[str],
    tier_ids: list[str],
    ci_uuid: str | None,
    ci_name: str | None,
    vm_namespace: str | None,
    key_secret: str | None,
) -> None:
    """Remove everything the test created; failures log a warning and never mask the test result.

    The tenant itself — Tenant CR, namespace, key secret, disk image and
    Keycloak user — is torn down by the csp_vm_tenant fixture, so this covers
    only what the test body created: the ComputeInstance, the StorageClasses
    and any StorageTiers the body failed to delete.
    """
    vm_steps: list[tuple[str, Callable[[], None]]] = []
    if ci_uuid is not None:
        vm_steps.append((f"ComputeInstance {ci_uuid}", lambda: cli.delete_compute_instance(uuid=ci_uuid)))
    if ci_name is not None:
        vm_steps.append((f"ComputeInstance {ci_name} deletion wait", lambda: wait_for_deletion(k8s=k8s, name=ci_name)))
    if vm_namespace is not None:
        vm_steps.append((f"SSH helper in {vm_namespace}", lambda: guest_ssh.remove_helper(vm_namespace=vm_namespace)))
    if key_secret is not None:
        vm_steps.append((f"SSH key Secret {key_secret}", lambda: cli.delete_secret(name=key_secret)))
    for description, step in vm_steps:
        try:
            step()
        except Exception:
            logger.warning("%s cleanup failed", description, exc_info=True)

    for sc_name in sc_names:
        try:
            k8s.delete(resource="storageclass", name=sc_name, wait=False)
        except Exception:
            logger.warning("StorageClass cleanup failed for %s", sc_name, exc_info=True)

    for tier_id in tier_ids:
        try:
            private_grpc.delete_storage_tier(tier_id=tier_id)
        except subprocess.CalledProcessError as exc:
            output = ((exc.stdout or "") + (exc.stderr or "")).lower()
            if "not found" not in output:
                logger.warning("StorageTier cleanup failed for %s", tier_id, exc_info=True)
        except Exception:
            logger.warning("StorageTier cleanup failed for %s", tier_id, exc_info=True)
