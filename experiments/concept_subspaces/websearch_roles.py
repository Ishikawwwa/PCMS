"""Connect the source-local role reader to the existing checkpoint and trace."""

from . import role_interpretations as roles
from .websearch_discovery import DiscoveryReader
from .websearch_independent import FORMAT_ERROR


class RoleReader(DiscoveryReader):
    def role_ask(self, policy, data, schema):
        if policy not in (roles.LABEL, roles.RESOLVE):
            return self.structured(policy, data, schema)
        try:
            return self.ask(policy, data, schema)
        except ValueError as exc:
            if str(exc) != FORMAT_ERROR:
                raise
            self.trace.emit(
                "error",
                "Unresolved structured evidence",
                turn=self.turn,
                stage=policy.splitlines()[0],
            )
            if policy == roles.LABEL:
                return {"values": []}
            return {"choice": "unresolved", "incompatible": []}

    def refine(self, request, candidates, grades, origins, winner, reason):
        def emit(title, **data):
            self.trace.emit("memory", title, turn=self.turn, **data)

        return roles.review(
            self.query,
            request,
            candidates,
            grades,
            origins,
            winner,
            reason,
            self.checked,
            self.role_ask,
            emit,
            self.progress,
        )
