"""Tests for the dependency constraints this package publishes.

``uv.lock`` is a development artifact: it is excluded from wheels, so what
consumers actually resolve against is the ``dependencies`` metadata built from
``pyproject.toml``. A locked CI run therefore proves nothing about a fresh
install, and the checks below assert the published metadata rather than the
installed versions.
"""

from importlib.metadata import requires

from packaging.requirements import Requirement


def _constraint(distribution: str) -> Requirement:
    """Return the published requirement on ``distribution``."""
    for entry in requires("fastmcp-seaworthy") or []:
        requirement = Requirement(entry)
        if requirement.name == distribution and requirement.marker is None:
            return requirement
    raise AssertionError(f"{distribution} is not a declared dependency")


class TestPublishedDependencyConstraints:
    """Versions this code cannot run on must be unresolvable for consumers."""

    def test_fastmcp_before_4_2_10_is_excluded(self):
        """4.2.10 is the first release with ``FastMCP.lifespan_context()`` and
        ``http_app(auth=...)``, which serve_http() is built on.

        It also keeps every OAuthProxy security fix of the 4.0 line out of
        reach of a downgrade: 4.0.4 rejects ID-JAG tokens unless identity
        assertion is configured, 4.0.6 keeps Google access tokens out of
        request URLs, and 4.0.8 revokes the upstream refresh token instead of
        sending the proxy's own token upstream.
        """
        specifier = _constraint("fastmcp").specifier
        assert not specifier.contains("4.2.9")
        assert not specifier.contains("4.0.7")
        assert specifier.contains("4.2.10")

    def test_fastmcp_5_is_excluded(self):
        """ClientAllowlist depends on OAuthProxy's private API.

        It reads ``_upstream_client_id`` and ``_cimd_manager`` and replaces
        ``get_client`` and ``register_client`` on the provider instance.
        Private attributes carry no compatibility promise, so a major that
        renames or reshapes them must be unresolvable rather than break every
        consumer at startup -- or, worse, let unlisted clients through.
        """
        specifier = _constraint("fastmcp").specifier
        assert not specifier.contains("5.0.0")
        assert specifier.contains("4.2.10")
