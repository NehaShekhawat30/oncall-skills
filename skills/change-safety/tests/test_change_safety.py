#!/usr/bin/env python3
"""Tests for risk_check.py and rollback_check.py. Stdlib unittest only.

Run: python3 -m unittest discover -s tests -v   (from skill root)
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SKILL, "scripts"))

import risk_check as rc  # noqa: E402
import rollback_check as rb  # noqa: E402


def deployment(**over):
    d = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "web", "namespace": "prod"},
        "spec": {
            "replicas": 4,
            "strategy": {
                "type": "RollingUpdate",
                "rollingUpdate": {"maxUnavailable": "25%"},
            },
            "selector": {"matchLabels": {"app": "web"}},
            "template": {
                "metadata": {"labels": {"app": "web"}},
                "spec": {
                    "containers": [
                        {
                            "name": "web",
                            "image": "registry.example.com/web:1.0.0",
                            "ports": [{"containerPort": 8080}],
                            "env": [{"name": "MODE", "value": "prod"}],
                            "resources": {
                                "requests": {"cpu": "250m", "memory": "256Mi"},
                                "limits": {"cpu": "500m", "memory": "512Mi"},
                            },
                            "readinessProbe": {
                                "httpGet": {"path": "/readyz", "port": 8080}
                            },
                            "livenessProbe": {
                                "httpGet": {"path": "/healthz", "port": 8080}
                            },
                        }
                    ]
                },
            },
        },
    }
    d.update(over)
    return d


def container(d):
    return d["spec"]["template"]["spec"]["containers"][0]


def rules(before, after):
    F, blast = rc.analyse(before, after)
    return F, blast, {f["rule"] for f in F.items}


class TestYamlParser(unittest.TestCase):
    def test_nested_and_list_of_dicts(self):
        doc = rc.parse_yaml(
            "spec:\n  replicas: 3\n  containers:\n"
            "    - name: web\n      image: web:1.0\n"
            "    - name: side\n      image: side:2.0\n"
        )
        self.assertEqual(doc["spec"]["replicas"], 3)
        self.assertEqual(
            [c["name"] for c in doc["spec"]["containers"]], ["web", "side"]
        )

    def test_flow_collections_and_quoted_colon(self):
        doc = rc.parse_yaml(
            'labels: {app: web, tier: "a: b"}\nargs: ["--x=1", nginx:1.25]\n'
        )
        self.assertEqual(doc["labels"], {"app": "web", "tier": "a: b"})
        self.assertEqual(doc["args"], ["--x=1", "nginx:1.25"])

    def test_scalars(self):
        doc = rc.parse_yaml(
            "a: true\nb: false\nc: null\nd: 42\ne: 1.5\nf: 25%\ng: '0123'\nh: 512Mi\n"
        )
        self.assertEqual(
            doc,
            {
                "a": True,
                "b": False,
                "c": None,
                "d": 42,
                "e": 1.5,
                "f": "25%",
                "g": "0123",
                "h": "512Mi",
            },
        )

    def test_multi_document_and_comments(self):
        docs = rc.parse_yaml_documents(
            "# comment\nkind: ConfigMap # trailing\nmetadata: {name: a}\n"
            "---\nkind: Secret\nmetadata: {name: b}\n"
        )
        self.assertEqual([d["kind"] for d in docs], ["ConfigMap", "Secret"])

    def test_block_scalar_and_same_indent_list(self):
        doc = rc.parse_yaml(
            "data:\n  app.yaml: |\n    key: value\n    other: 1\n"
            "tolerations:\n- key: dedicated\n  effect: NoSchedule\n"
        )
        self.assertIn("key: value", doc["data"]["app.yaml"])
        self.assertEqual(doc["tolerations"][0]["effect"], "NoSchedule")

    def test_empty_and_garbage_do_not_crash(self):
        self.assertEqual(rc.parse_yaml_documents(""), [])
        self.assertIsNone(rc.parse_yaml(""))
        rc.parse_yaml_documents("just a string\n---\n- a\n- b\n")


class TestRiskRules(unittest.TestCase):
    def test_identical_is_low_no_findings(self):
        F, blast, found = rules([deployment()], [deployment()])
        self.assertEqual(F.risk_level(), "low")
        self.assertEqual(found, set())
        self.assertEqual(blast["resources_touched"], 0)

    def test_safe_image_bump_low(self):
        after = deployment()
        container(after)["image"] = "registry.example.com/web:1.0.1"
        F, blast, found = rules([deployment()], [after])
        self.assertEqual(F.risk_level(), "low")
        self.assertEqual(found, {"image-change"})
        self.assertEqual(blast["replicas_before"], 4)
        self.assertFalse(blast["stateful"])

    def test_replicas_to_zero_critical(self):
        after = deployment()
        after["spec"]["replicas"] = 0
        F, _, found = rules([deployment()], [after])
        self.assertIn("replicas-to-zero", found)
        self.assertEqual(F.risk_level(), "critical")

    def test_latest_and_untagged(self):
        for img in (
            "registry.example.com/web:latest",
            "web",
            "registry.example.com:5000/web",
        ):
            after = deployment()
            container(after)["image"] = img
            _, _, found = rules([deployment()], [after])
            self.assertIn("image-latest-or-untagged", found, img)
        after = deployment()
        container(after)["image"] = "web@sha256:" + "a" * 64
        _, _, found = rules([deployment()], [after])
        self.assertNotIn("image-latest-or-untagged", found)

    def test_limits_and_probes_removed(self):
        after = deployment()
        c = container(after)
        del c["resources"]["limits"], c["readinessProbe"], c["livenessProbe"]
        F, _, found = rules([deployment()], [after])
        self.assertIn("resource-limits-removed", found)
        self.assertIn("probe-removed", found)
        self.assertEqual(F.risk_level(), "high")

    def test_env_removed_and_config_key_removed(self):
        after = deployment()
        container(after)["env"] = []
        cm_b = {
            "kind": "ConfigMap",
            "metadata": {"name": "c", "namespace": "prod"},
            "data": {"a": "1", "b": "2"},
        }
        cm_a = copy.deepcopy(cm_b)
        del cm_a["data"]["b"]
        _, _, found = rules([deployment(), cm_b], [after, cm_a])
        self.assertIn("env-var-removed", found)
        self.assertIn("configmap-key-removed", found)

    def test_secret_values_never_in_evidence(self):
        b = {
            "kind": "Secret",
            "metadata": {"name": "s", "namespace": "prod"},
            "stringData": {"password": "hunter2-secret-value"},
        }
        a = copy.deepcopy(b)
        a["stringData"]["password"] = "new-secret-value"
        F, _, found = rules([b], [a])
        self.assertIn("secret-value-changed", found)
        blob = json.dumps(F.items)
        self.assertNotIn("hunter2", blob)
        self.assertNotIn("new-secret-value", blob)

    def test_selector_change_and_service_blackhole(self):
        after = deployment()
        after["spec"]["selector"]["matchLabels"]["app"] = "web-v2"
        after["spec"]["template"]["metadata"]["labels"]["app"] = "web-v2"
        svc = {
            "kind": "Service",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {
                "selector": {"app": "web"},
                "ports": [{"port": 80, "targetPort": 8080}],
            },
        }
        F, _, found = rules([deployment(), svc], [after, svc])
        self.assertIn("selector-change", found)
        self.assertIn("service-selector-no-endpoints", found)
        self.assertEqual(F.risk_level(), "critical")

    def test_namespace_change_not_delete_create(self):
        after = deployment()
        after["metadata"]["namespace"] = "staging"
        F, blast, found = rules([deployment()], [after])
        self.assertIn("namespace-change", found)
        self.assertNotIn("resource-deleted", found)
        self.assertEqual(F.risk_level(), "critical")

    def test_pdb_and_networkpolicy_deleted(self):
        pdb = {
            "kind": "PodDisruptionBudget",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {"minAvailable": 2},
        }
        net = {
            "kind": "NetworkPolicy",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {"podSelector": {}, "policyTypes": ["Ingress"]},
        }
        _, _, found = rules([deployment(), pdb, net], [deployment()])
        self.assertIn("pdb-deleted", found)
        self.assertIn("networkpolicy-deleted", found)

    def test_pdb_weakened(self):
        b = {
            "kind": "PodDisruptionBudget",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {"minAvailable": "75%"},
        }
        a = copy.deepcopy(b)
        a["spec"]["minAvailable"] = "25%"
        _, _, found = rules([b], [a])
        self.assertIn("pdb-weakened", found)

    def test_service_and_ingress_changes(self):
        svc_b = {
            "kind": "Service",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {
                "selector": {"app": "web"},
                "ports": [{"name": "http", "port": 80, "targetPort": 8080}],
            },
        }
        svc_a = copy.deepcopy(svc_b)
        svc_a["spec"]["ports"][0]["targetPort"] = 9090
        ing_b = {
            "kind": "Ingress",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {
                "rules": [{"host": "example.com"}],
                "tls": [{"hosts": ["example.com"]}],
            },
        }
        ing_a = copy.deepcopy(ing_b)
        ing_a["spec"]["rules"][0]["host"] = "new.example.com"
        del ing_a["spec"]["tls"]
        _, _, found = rules([svc_b, ing_b], [svc_a, ing_a])
        self.assertIn("service-targetport-change", found)
        self.assertIn("ingress-host-change", found)
        self.assertIn("ingress-tls-removed", found)

    def test_strategy_max_unavailable_100(self):
        after = deployment()
        after["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] = "100%"
        F, _, found = rules([deployment()], [after])
        self.assertIn("strategy-max-unavailable-100", found)
        self.assertEqual(F.risk_level(), "critical")

    def test_affinity_toleration_removed(self):
        before = deployment()
        ps = before["spec"]["template"]["spec"]
        ps["tolerations"] = [{"key": "dedicated", "effect": "NoSchedule"}]
        ps["affinity"] = {
            "podAntiAffinity": {"preferredDuringSchedulingIgnoredDuringExecution": []}
        }
        _, _, found = rules([before], [deployment()])
        self.assertIn("tolerations-removed", found)
        self.assertIn("affinity-removed", found)

    def test_hpa_drastic(self):
        b = {
            "kind": "HorizontalPodAutoscaler",
            "metadata": {"name": "web", "namespace": "prod"},
            "spec": {"minReplicas": 4, "maxReplicas": 20},
        }
        a = copy.deepcopy(b)
        a["spec"] = {"minReplicas": 1, "maxReplicas": 8}
        _, _, found = rules([b], [a])
        self.assertIn("hpa-max-halved", found)
        self.assertIn("hpa-min-halved", found)

    def test_pvc_shrink_critical_and_stateful_blast(self):
        b = {
            "kind": "PersistentVolumeClaim",
            "metadata": {"name": "data", "namespace": "prod"},
            "spec": {
                "accessModes": ["ReadWriteOnce"],
                "storageClassName": "fast",
                "resources": {"requests": {"storage": "100Gi"}},
            },
        }
        a = copy.deepcopy(b)
        a["spec"]["resources"]["requests"]["storage"] = "50Gi"
        F, blast, found = rules([b], [a])
        self.assertIn("pvc-storage-shrink", found)
        self.assertTrue(blast["stateful"])
        self.assertEqual(F.risk_level(), "critical")

    def test_rbac_widening_and_cluster_admin(self):
        role_b = {
            "kind": "Role",
            "metadata": {"name": "r", "namespace": "prod"},
            "rules": [
                {"apiGroups": [""], "resources": ["configmaps"], "verbs": ["get"]}
            ],
        }
        role_a = copy.deepcopy(role_b)
        role_a["rules"][0]["verbs"] = ["*"]
        bind_b = {
            "kind": "ClusterRoleBinding",
            "metadata": {"name": "b"},
            "roleRef": {"kind": "ClusterRole", "name": "view"},
            "subjects": [{"kind": "ServiceAccount", "name": "web"}],
        }
        bind_a = copy.deepcopy(bind_b)
        bind_a["roleRef"]["name"] = "cluster-admin"
        F, _, found = rules([role_b, bind_b], [role_a, bind_a])
        self.assertIn("rbac-wildcard-added", found)
        self.assertIn("rbac-cluster-admin-binding", found)
        self.assertEqual(F.risk_level(), "critical")

    def test_networkpolicy_allow_all(self):
        b = {
            "kind": "NetworkPolicy",
            "metadata": {"name": "n", "namespace": "prod"},
            "spec": {
                "podSelector": {"matchLabels": {"app": "web"}},
                "policyTypes": ["Ingress"],
                "ingress": [
                    {"from": [{"podSelector": {"matchLabels": {"app": "gw"}}}]}
                ],
            },
        }
        a = copy.deepcopy(b)
        a["spec"]["ingress"] = [{"from": [{"ipBlock": {"cidr": "0.0.0.0/0"}}]}]
        _, _, found = rules([b], [a])
        self.assertIn("networkpolicy-allow-all", found)

    def test_privileged_container(self):
        after = deployment()
        container(after)["securityContext"] = {"privileged": True}
        F, _, found = rules([deployment()], [after])
        self.assertIn("privileged-container", found)
        self.assertEqual(F.risk_level(), "critical")

    def test_medium_escalation(self):
        # Three mediums together escalate to high.
        after = deployment()
        c = container(after)
        c["env"] = [{"name": "MODE", "value": "staging"}]  # env-var-changed
        del c["resources"]["requests"]  # requests removed
        del c["livenessProbe"]  # probe-removed (medium)
        F, _, found = rules([deployment()], [after])
        mediums = [f for f in F.items if f["severity"] == "medium"]
        self.assertGreaterEqual(len(mediums), 3)
        self.assertEqual(F.risk_level(), "high")

    def test_diff_mode(self):
        diff = (
            "--- a/deploy.yaml\n+++ b/deploy.yaml\n@@ -1,3 +1,3 @@\n"
            "-  replicas: 4\n+  replicas: 0\n"
            "-          image: web:1.0.0\n+          image: web:latest\n"
            "-          readinessProbe:\n"
        )
        F, blast = rc.analyse_diff(diff)
        found = {f["rule"] for f in F.items}
        self.assertIn("replicas-to-zero", found)
        self.assertIn("image-latest-or-untagged", found)
        self.assertIn("probe-removed", found)
        self.assertEqual(blast["resources"], ["deploy.yaml"])

    def test_plan_text_sql_migration_rules_fire(self):
        cases = [
            (
                "ALTER TABLE users ADD COLUMN role TEXT NOT NULL;",
                "sql-add-column-not-null",
                "high",
            ),
            (
                "CREATE INDEX idx_orders_user ON orders (user_id);",
                "sql-non-concurrent-index",
                "high",
            ),
            (
                "CREATE UNIQUE INDEX idx_users_email ON users (email);",
                "sql-non-concurrent-index",
                "high",
            ),
            (
                "ALTER TABLE users RENAME COLUMN name TO full_name;",
                "sql-rename-schema-object",
                "high",
            ),
            (
                "ALTER TABLE orders RENAME TO orders_v2;",
                "sql-rename-schema-object",
                "high",
            ),
            ("DELETE FROM sessions;", "sql-unscoped-dml", "critical"),
            ("UPDATE users SET active = false;", "sql-unscoped-dml", "critical"),
            (
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "sql-set-not-null",
                "high",
            ),
        ]
        for sql, expected_rule, expected_sev in cases:
            with self.subTest(sql=sql):
                F, _ = rc.analyse_diff(sql)
                matches = [f for f in F.items if f["rule"] == expected_rule]
                self.assertTrue(
                    matches, f"Expected {expected_rule} for {sql!r}, got {F.items}"
                )
                self.assertEqual(matches[0]["severity"], expected_sev)

    def test_plan_text_sql_safe_counterparts_and_comments_stay_clean(self):
        safe_plans = [
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'member';",
            "ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'member' NOT NULL;",
            "CREATE INDEX CONCURRENTLY idx_orders_user ON orders (user_id);",
            "CREATE UNIQUE INDEX CONCURRENTLY idx_users_email ON users (email);",
            "DELETE FROM sessions WHERE expired_at < NOW();",
            "DELETE FROM sessions\nWHERE expired_at < NOW();",
            "UPDATE users SET active = false WHERE id = 42;",
            "UPDATE users\nSET active = false\nWHERE id = 42;",
            (
                "Step 1: backfill nulls and add CHECK (email IS NOT NULL) NOT VALID.\n"
                "Step 2: ALTER TABLE users VALIDATE CONSTRAINT users_email_nn;\n"
                "Step 3: ALTER TABLE users ALTER COLUMN email SET NOT NULL;"
            ),
            (
                "-- Do not run CREATE INDEX without CONCURRENTLY or DELETE FROM users;\n"
                "# Avoid ALTER TABLE t RENAME COLUMN a TO b\n"
                "/* ALTER TABLE users ADD COLUMN role TEXT NOT NULL; */\n"
                "SELECT 1;"
            ),
        ]
        for sql in safe_plans:
            with self.subTest(sql=sql):
                F, _ = rc.analyse_diff(sql)
                self.assertEqual(
                    F.items, [], f"Unexpected findings for safe plan {sql!r}: {F.items}"
                )

    def test_plan_text_sql_diff_and_multiline_edges(self):
        # Removing a dangerous statement in a diff is not itself dangerous;
        # context lines are not judged either. Added lines still fire.
        diff = (
            "--- a/m.sql\n+++ b/m.sql\n@@ -1,2 +1,2 @@\n"
            "-DELETE FROM users;\n DELETE FROM sessions;\n"
            "+DELETE FROM users WHERE id = 1;"
        )
        F, _ = rc.analyse_diff(diff)
        self.assertEqual(F.items, [])
        F, _ = rc.analyse_diff(
            diff.replace("+DELETE FROM users WHERE id = 1;", "+DELETE FROM users;")
        )
        self.assertIn("sql-unscoped-dml", [f["rule"] for f in F.items])
        # Multi-line UPDATE with SET on the next line and no WHERE fires;
        # the scoped form stays clean.
        F, _ = rc.analyse_diff("UPDATE users\nSET active = false;")
        self.assertIn("sql-unscoped-dml", [f["rule"] for f in F.items])
        F, _ = rc.analyse_diff("UPDATE users\nSET active = false\nWHERE id = 1;")
        self.assertEqual(F.items, [])
        # DEFAULT on the following line is still a default.
        F, _ = rc.analyse_diff(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL\nDEFAULT 'member';"
        )
        self.assertEqual(F.items, [])
        # Renaming an index does not break deployed binaries.
        F, _ = rc.analyse_diff("ALTER INDEX idx_users_email RENAME TO idx_users_mail;")
        self.assertEqual(F.items, [])


class TestRollbackCheck(unittest.TestCase):
    SIGNALS = {"stateful": False, "migration": False, "kinds": set(), "images": set()}

    def verdict(self, text, signals=None):
        C = rb.check_plan(text, signals or dict(self.SIGNALS))
        fails = [c for c in C.items if c["status"] == "fail"]
        warns = [c for c in C.items if c["status"] == "warn"]
        return C, fails, warns

    def test_good_plan_passes_all(self):
        with open(os.path.join(SKILL, "examples", "change-plan-good.md")) as fh:
            C, fails, warns = self.verdict(fh.read())
        self.assertEqual(fails, [])
        self.assertEqual(warns, [])

    def test_bad_plan_fails(self):
        with open(os.path.join(SKILL, "examples", "change-plan-bad.md")) as fh:
            C, fails, _ = self.verdict(fh.read())
        failed = {c["check"] for c in fails}
        self.assertIn("previous-version-named", failed)
        self.assertIn("revert-command", failed)
        self.assertIn("data-migration-reversibility", failed)
        self.assertIn("config-code-separated", failed)
        self.assertIn("verification-after-rollback", failed)

    def test_vague_previous_version_fails_named_passes(self):
        _, fails, _ = self.verdict("Rollback to the previous version if needed.")
        self.assertIn("previous-version-named", {c["check"] for c in fails})
        C, fails, _ = self.verdict(
            "Previous version: registry.example.com/web:1.0.0. "
            "Revert: kubectl rollout undo deployment/web -n prod"
        )
        self.assertNotIn("previous-version-named", {c["check"] for c in fails})
        self.assertNotIn("revert-command", {c["check"] for c in fails})

    def test_no_migration_statement_passes(self):
        C, fails, _ = self.verdict("No data migration. Stateless service.")
        check = [c for c in C.items if c["check"] == "data-migration-reversibility"][0]
        self.assertEqual(check["status"], "pass")

    def test_stateful_manifest_raises_bar(self):
        signals = dict(self.SIGNALS, stateful=True)
        _, fails, _ = self.verdict("Deploy web:1.0.1.", signals)
        self.assertIn("data-migration-reversibility", {c["check"] for c in fails})

    def test_json_plan(self):
        plan = {
            "previous_version": "web:1.0.0",
            "revert": "helm rollback web 3",
            "notes": "no data migration, config unchanged, owner: sam",
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(plan, fh)
            path = fh.name
        try:
            _, text = rb.load_plan(path)
            C, fails, _ = self.verdict(text)
            self.assertNotIn("revert-command", {c["check"] for c in fails})
        finally:
            os.unlink(path)


class TestCliAndExamples(unittest.TestCase):
    def run_cli(self, *argv):
        return subprocess.run(
            [sys.executable] + list(argv), capture_output=True, text=True, cwd=SKILL
        )

    def example(self, name, *extra):
        p = self.run_cli(
            "scripts/risk_check.py",
            "--before",
            "examples/%s/before.yaml" % name,
            "--after",
            "examples/%s/after.yaml" % name,
            *extra,
        )
        return p, json.loads(p.stdout)

    def test_example_a_low(self):
        p, out = self.example("a-safe-image-bump")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(out["risk_level"], "low")
        self.assertEqual(out["gate"], "proceed")

    def test_example_b_critical_and_fail_on(self):
        p, out = self.example("b-dangerous-change", "--fail-on", "high")
        self.assertEqual(p.returncode, 2)
        self.assertEqual(out["risk_level"], "critical")
        found = {f["rule"] for f in out["findings"]}
        for rule in (
            "replicas-to-zero",
            "image-latest-or-untagged",
            "probe-removed",
            "resource-limits-removed",
            "pdb-deleted",
            "networkpolicy-deleted",
            "rbac-wildcard-added",
            "configmap-key-removed",
            "env-var-removed",
            "strategy-max-unavailable-100",
        ):
            self.assertIn(rule, found)
        self.assertEqual(out["blast_radius"]["replicas_after"], 0)

    def test_example_c_selector_break(self):
        _, out = self.example("c-selector-break")
        self.assertEqual(out["risk_level"], "critical")
        self.assertIn(
            "service-selector-no-endpoints", {f["rule"] for f in out["findings"]}
        )

    def test_rollback_cli_good_and_bad(self):
        p = self.run_cli(
            "scripts/rollback_check.py",
            "examples/change-plan-good.md",
            "--after",
            "examples/a-safe-image-bump/after.yaml",
        )
        self.assertEqual(json.loads(p.stdout)["verdict"], "ready")
        p = self.run_cli(
            "scripts/rollback_check.py", "examples/change-plan-bad.md", "--strict"
        )
        self.assertEqual(p.returncode, 2)
        self.assertEqual(json.loads(p.stdout)["verdict"], "not-ready")

    def test_missing_input_is_json_error_exit_1(self):
        p = self.run_cli(
            "scripts/risk_check.py",
            "--before",
            "nope.yaml",
            "--after",
            "examples/a-safe-image-bump/after.yaml",
        )
        self.assertEqual(p.returncode, 1)
        self.assertIn("error", json.loads(p.stdout))

    def test_directory_input(self):
        with tempfile.TemporaryDirectory() as td:
            for side in ("before", "after"):
                os.mkdir(os.path.join(td, side))
                with (
                    open(
                        os.path.join(
                            SKILL, "examples", "a-safe-image-bump", side + ".yaml"
                        )
                    ) as src,
                    open(os.path.join(td, side, "deploy.yaml"), "w") as dst,
                ):
                    dst.write(src.read())
            p = self.run_cli(
                "scripts/risk_check.py",
                "--before",
                os.path.join(td, "before"),
                "--after",
                os.path.join(td, "after"),
            )
            self.assertEqual(json.loads(p.stdout)["risk_level"], "low")


if __name__ == "__main__":
    unittest.main()


class AppConfigTest(unittest.TestCase):
    def test_retry_storm_config_flagged(self):
        import os
        import tempfile

        before = "service: api\ndependencies:\n  payments:\n    timeout_seconds: 30\n    max_retries: 3\n    retry_backoff: exponential\n    circuit_breaker: true\n"
        after = (
            before.replace("30", "300")
            .replace("max_retries: 3", "max_retries: 10")
            .replace("exponential", "none")
            .replace("true", "false")
        )
        with tempfile.TemporaryDirectory() as td:
            b, a = os.path.join(td, "b.yaml"), os.path.join(td, "a.yaml")
            open(b, "w").write(before)
            open(a, "w").write(after)
            out = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SKILL, "scripts", "risk_check.py"),
                    "--before",
                    b,
                    "--after",
                    a,
                ],
                capture_output=True,
                text=True,
            )
        rules = {f["rule"] for f in json.loads(out.stdout)["findings"]}
        self.assertTrue(
            {
                "retry-amplification",
                "timeout-blowup",
                "circuit-breaker-disabled",
                "retry-backoff-removed",
            }
            <= rules
        )


class AppConfigCapacityTest(unittest.TestCase):
    def _rules(self, before, after):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            b, a = os.path.join(td, "b.yaml"), os.path.join(td, "a.yaml")
            open(b, "w").write(before)
            open(a, "w").write(after)
            out = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SKILL, "scripts", "risk_check.py"),
                    "--before",
                    b,
                    "--after",
                    a,
                ],
                capture_output=True,
                text=True,
            )
        return {f["rule"] for f in json.loads(out.stdout)["findings"]}

    def test_pool_queue_concurrency_blowups_flagged(self):
        before = (
            "service: api\ndatabase:\n  connection_pool_size: 20\n"
            "workers:\n  queue_capacity: 500\n  max_concurrency: 50\n"
        )
        after = (
            before.replace(": 20", ": 200")
            .replace(": 500", ": 20000")
            .replace(": 50", ": 500")
        )
        self.assertTrue(
            {"connection-pool-blowup", "queue-depth-blowup", "concurrency-blowup"}
            <= self._rules(before, after)
        )

    def test_shrinks_flag_and_flag_flip(self):
        before = (
            "service: api\ndatabase:\n  connection_pool_size: 90\n"
            "workers:\n  queue_capacity: 800\nfeature_flags:\n  new_flow: false\n"
        )
        after = (
            before.replace(": 90", ": 20")
            .replace(": 800", ": 100")
            .replace("false", "true")
        )
        self.assertTrue(
            {"connection-pool-starvation", "queue-capacity-cut", "feature-flag-flip"}
            <= self._rules(before, after)
        )

    def test_modest_tuning_is_clean(self):
        before = "service: api\ndatabase:\n  connection_pool_size: 20\nworkers:\n  queue_capacity: 500\n"
        after = before.replace(": 20", ": 25").replace(": 500", ": 600")
        self.assertEqual(self._rules(before, after), set())


class AppConfigCacheBatchRolloutTest(unittest.TestCase):
    def _rules(self, before, after):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            b, a = os.path.join(td, "b.yaml"), os.path.join(td, "a.yaml")
            open(b, "w").write(before)
            open(a, "w").write(after)
            out = subprocess.run(
                [
                    sys.executable,
                    os.path.join(SKILL, "scripts", "risk_check.py"),
                    "--before",
                    b,
                    "--after",
                    a,
                ],
                capture_output=True,
                text=True,
            )
        return {f["rule"] for f in json.loads(out.stdout)["findings"]}

    def test_cache_batch_rollout_dangers_flagged(self):
        before = (
            "service: api\ncache:\n  ttl_seconds: 300\n  enabled: true\n"
            "ingest:\n  batch_size: 100\nfeature_flags:\n"
            "  new_flow_rollout_percentage: 5\n"
        )
        after = (
            before.replace(": 300", ": 0")
            .replace(": 100", ": 1000")
            .replace(": 5", ": 100")
        )
        self.assertTrue(
            {"cache-ttl-cut", "batch-size-blowup", "flag-rollout-blowup"}
            <= self._rules(before, after)
        )

    def test_cache_disabled_and_ttl_blowup_flagged(self):
        before = "service: api\ncache:\n  ttl_seconds: 60\n  enabled: true\n"
        after = before.replace(": 60", ": 3600").replace("true", "false")
        self.assertTrue(
            {"cache-ttl-blowup", "cache-disabled"} <= self._rules(before, after)
        )

    def test_modest_cache_batch_rollout_tuning_is_clean(self):
        before = (
            "service: api\ncache:\n  ttl_seconds: 300\n  enabled: true\n"
            "ingest:\n  batch_size: 100\nfeature_flags:\n"
            "  new_flow_rollout_percentage: 5\n"
        )
        after = (
            before.replace(": 300", ": 360")
            .replace(": 100", ": 120")
            .replace(": 5", ": 10")
        )
        self.assertEqual(self._rules(before, after), set())

    def test_token_ttl_is_not_a_cache_ttl(self):
        before = "service: api\nauth:\n  token_ttl_seconds: 3600\n"
        after = before.replace(": 3600", ": 60")
        self.assertNotIn("cache-ttl-cut", self._rules(before, after))


def cronjob(
    schedule="0 * * * *",
    suspend=False,
    concurrency="Forbid",
    image="registry.example.com/billing:1.0.0",
):
    return {
        "apiVersion": "batch/v1",
        "kind": "CronJob",
        "metadata": {"name": "billing", "namespace": "prod"},
        "spec": {
            "schedule": schedule,
            "suspend": suspend,
            "concurrencyPolicy": concurrency,
            "jobTemplate": {
                "spec": {
                    "template": {
                        "spec": {
                            "restartPolicy": "OnFailure",
                            "containers": [{"name": "billing", "image": image}],
                        }
                    }
                }
            },
        },
    }


def argo_app(
    target="v1.2.3",
    prune=False,
    self_heal=False,
    automated=True,
    namespace="prod",
    path="k8s/prod",
):
    spec = {
        "source": {
            "repoURL": "https://example.com/repo.git",
            "path": path,
            "targetRevision": target,
        },
        "destination": {
            "server": "https://kubernetes.default.svc",
            "namespace": namespace,
        },
    }
    if automated:
        spec["syncPolicy"] = {"automated": {"prune": prune, "selfHeal": self_heal}}
    return {
        "apiVersion": "argoproj.io/v1alpha1",
        "kind": "Application",
        "metadata": {"name": "web", "namespace": "argocd"},
        "spec": spec,
    }


class TestCronJob(unittest.TestCase):
    def test_suspend_flagged(self):
        _, _, found = rules([cronjob()], [cronjob(suspend=True)])
        self.assertIn("cronjob-suspended", found)

    def test_schedule_frequency_blowup_flagged_high(self):
        F, _, found = rules([cronjob()], [cronjob(schedule="* * * * *")])
        self.assertIn("cronjob-schedule-frequency", found)
        sev = [
            f["severity"] for f in F.items if f["rule"] == "cronjob-schedule-frequency"
        ]
        self.assertEqual(sev, ["high"])

    def test_schedule_slowdown_is_medium_change(self):
        _, _, found = rules([cronjob()], [cronjob(schedule="0 0 * * *")])
        self.assertIn("cronjob-schedule-changed", found)
        self.assertNotIn("cronjob-schedule-frequency", found)

    def test_concurrency_allow_flagged(self):
        _, _, found = rules([cronjob()], [cronjob(concurrency="Allow")])
        self.assertIn("cronjob-concurrency-allow", found)

    def test_concurrency_policy_removed_defaults_to_allow(self):
        after = cronjob()
        del after["spec"]["concurrencyPolicy"]
        _, _, found = rules([cronjob()], [after])
        self.assertIn("cronjob-concurrency-allow", found)

    def test_image_bump_only_is_clean(self):
        _, _, found = rules(
            [cronjob()], [cronjob(image="registry.example.com/billing:1.0.1")]
        )
        self.assertEqual(found - {"image-change"}, set())

    def test_unchanged_is_clean(self):
        _, _, found = rules([cronjob()], [cronjob()])
        self.assertEqual(found, set())

    def test_cron_estimator(self):
        self.assertEqual(rc._cron_runs_per_day("0 * * * *"), 24)
        self.assertEqual(rc._cron_runs_per_day("@hourly"), 24)
        self.assertEqual(rc._cron_runs_per_day("*/15 * * * *"), 96)
        self.assertAlmostEqual(rc._cron_runs_per_day("0 0 * * 1"), 1 / 7)
        self.assertIsNone(rc._cron_runs_per_day("not a schedule"))
        self.assertIsNone(rc._cron_runs_per_day("0 0 * *"))


class TestArgoCDApplication(unittest.TestCase):
    def test_prune_enabled_critical(self):
        F, _, found = rules([argo_app()], [argo_app(prune=True)])
        self.assertIn("argocd-prune-enabled", found)
        sev = [f["severity"] for f in F.items if f["rule"] == "argocd-prune-enabled"]
        self.assertEqual(sev, ["critical"])

    def test_selfheal_enabled_flagged(self):
        _, _, found = rules([argo_app()], [argo_app(self_heal=True)])
        self.assertIn("argocd-selfheal-enabled", found)

    def test_automated_sync_newly_enabled_flagged(self):
        _, _, found = rules([argo_app(automated=False)], [argo_app()])
        self.assertIn("argocd-automated-sync-enabled", found)

    def test_target_revision_unpinned_flagged(self):
        for floating in ("HEAD", "main", "feature-branch"):
            _, _, found = rules([argo_app()], [argo_app(target=floating)])
            self.assertIn("argocd-target-revision-unpinned", found, floating)

    def test_pinned_tag_bump_is_clean(self):
        _, _, found = rules([argo_app()], [argo_app(target="v1.2.4")])
        self.assertEqual(found, set())

    def test_destination_namespace_change_critical(self):
        _, _, found = rules([argo_app()], [argo_app(namespace="staging")])
        self.assertIn("argocd-destination-change", found)

    def test_source_path_change_flagged(self):
        _, _, found = rules([argo_app()], [argo_app(path="k8s/staging")])
        self.assertIn("argocd-source-change", found)

    def test_non_argocd_application_ignored(self):
        before = argo_app()
        after = argo_app(prune=True)
        before["apiVersion"] = after["apiVersion"] = "example.com/v1"
        _, _, found = rules([before], [after])
        self.assertEqual(found, set())


def job(
    parallelism=2,
    completions=20,
    backoff=2,
    deadline=3600,
    image="registry.example.com/backfill:1.0.0",
):
    spec = {
        "template": {
            "spec": {
                "restartPolicy": "OnFailure",
                "containers": [{"name": "backfill", "image": image}],
            }
        }
    }
    if parallelism is not None:
        spec["parallelism"] = parallelism
    if completions is not None:
        spec["completions"] = completions
    if backoff is not None:
        spec["backoffLimit"] = backoff
    if deadline is not None:
        spec["activeDeadlineSeconds"] = deadline
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": "backfill", "namespace": "prod"},
        "spec": spec,
    }


class TestJob(unittest.TestCase):
    def test_parallelism_blowup_flagged(self):
        _, _, found = rules([job()], [job(parallelism=20)])
        self.assertIn("job-parallelism-blowup", found)

    def test_parallelism_from_default_flagged(self):
        _, _, found = rules([job(parallelism=None)], [job(parallelism=8)])
        self.assertIn("job-parallelism-blowup", found)

    def test_completions_blowup_flagged(self):
        _, _, found = rules([job()], [job(completions=200)])
        self.assertIn("job-completions-blowup", found)

    def test_backoff_limit_raise_flagged(self):
        _, _, found = rules([job()], [job(backoff=12)])
        self.assertIn("job-backoff-limit-blowup", found)

    def test_backoff_limit_removed_defaults_to_six(self):
        # Explicit 2 removed -> effective 6, a 3x retry budget.
        _, _, found = rules([job()], [job(backoff=None)])
        self.assertIn("job-backoff-limit-blowup", found)

    def test_backoff_limit_at_default_removed_is_clean(self):
        _, _, found = rules([job(backoff=6)], [job(backoff=None)])
        self.assertNotIn("job-backoff-limit-blowup", found)

    def test_active_deadline_removed_flagged(self):
        _, _, found = rules([job()], [job(deadline=None)])
        self.assertIn("job-active-deadline-removed", found)

    def test_active_deadline_blowup_flagged(self):
        _, _, found = rules([job()], [job(deadline=86400)])
        self.assertIn("job-active-deadline-blowup", found)

    def test_cronjob_job_template_checked(self):
        before = cronjob()
        after = cronjob()
        after["spec"]["jobTemplate"]["spec"]["parallelism"] = 16
        _, _, found = rules([before], [after])
        self.assertIn("job-parallelism-blowup", found)

    def test_small_tuning_and_image_bump_clean(self):
        _, _, found = rules(
            [job()],
            [
                job(
                    parallelism=3,
                    completions=30,
                    backoff=3,
                    deadline=5400,
                    image="registry.example.com/backfill:1.0.1",
                )
            ],
        )
        self.assertEqual(found - {"image-change"}, set())

    def test_unchanged_is_clean(self):
        _, _, found = rules([job()], [job()])
        self.assertEqual(found, set())


def service_account(automount=False):
    sa = {
        "apiVersion": "v1",
        "kind": "ServiceAccount",
        "metadata": {"name": "web", "namespace": "prod"},
    }
    if automount is not None:
        sa["automountServiceAccountToken"] = automount
    return sa


class TestServiceAccount(unittest.TestCase):
    def test_automount_enabled_on_account_flagged(self):
        _, _, found = rules([service_account()], [service_account(automount=True)])
        self.assertIn("automount-token-enabled", found)

    def test_automount_removed_on_account_defaults_true(self):
        _, _, found = rules([service_account()], [service_account(automount=None)])
        self.assertIn("automount-token-enabled", found)

    def test_automount_disabled_is_clean(self):
        _, _, found = rules([service_account(automount=True)], [service_account()])
        self.assertEqual(found, set())

    def test_automount_enabled_on_pod_spec_flagged(self):
        before, after = deployment(), deployment()
        before["spec"]["template"]["spec"]["automountServiceAccountToken"] = False
        after["spec"]["template"]["spec"]["automountServiceAccountToken"] = True
        _, _, found = rules([before], [after])
        self.assertIn("automount-token-enabled", found)

    def test_automount_removed_on_pod_spec_flagged(self):
        before, after = deployment(), deployment()
        before["spec"]["template"]["spec"]["automountServiceAccountToken"] = False
        _, _, found = rules([before], [after])
        self.assertIn("automount-token-enabled", found)

    def test_service_account_name_added_flagged(self):
        after = deployment()
        after["spec"]["template"]["spec"]["serviceAccountName"] = "admin"
        _, _, found = rules([deployment()], [after])
        self.assertIn("service-account-change", found)

    def test_service_account_name_removed_flagged(self):
        before = deployment()
        before["spec"]["template"]["spec"]["serviceAccountName"] = "web"
        _, _, found = rules([before], [deployment()])
        self.assertIn("service-account-change", found)

    def test_unchanged_account_is_clean(self):
        _, _, found = rules([service_account()], [service_account()])
        self.assertEqual(found, set())


def pod_sc(d):
    return d["spec"]["template"]["spec"].setdefault("securityContext", {})


class TestConfinementProfiles(unittest.TestCase):
    def test_pod_seccomp_unconfined_flagged(self):
        before, after = deployment(), deployment()
        pod_sc(before)["seccompProfile"] = {"type": "RuntimeDefault"}
        pod_sc(after)["seccompProfile"] = {"type": "Unconfined"}
        _, _, found = rules([before], [after])
        self.assertIn("seccomp-unconfined", found)

    def test_container_apparmor_unconfined_flagged(self):
        before, after = deployment(), deployment()
        container(before)["securityContext"] = {
            "appArmorProfile": {"type": "Localhost", "localhostRef": "profiles/web"}
        }
        container(after)["securityContext"] = {
            "appArmorProfile": {"type": "Unconfined"}
        }
        _, _, found = rules([before], [after])
        self.assertIn("apparmor-unconfined", found)

    def test_explicit_unconfined_added_flagged(self):
        after = deployment()
        pod_sc(after)["seccompProfile"] = {"type": "Unconfined"}
        _, _, found = rules([deployment()], [after])
        self.assertIn("seccomp-unconfined", found)

    def test_pod_profile_removed_flagged(self):
        before = deployment()
        pod_sc(before)["seccompProfile"] = {"type": "RuntimeDefault"}
        pod_sc(before)["appArmorProfile"] = {"type": "RuntimeDefault"}
        _, _, found = rules([before], [deployment()])
        self.assertIn("seccomp-profile-removed", found)
        self.assertIn("apparmor-profile-removed", found)

    def test_container_profile_removed_but_pod_confines_clean(self):
        before, after = deployment(), deployment()
        for d in (before, after):
            pod_sc(d)["seccompProfile"] = {"type": "RuntimeDefault"}
        container(before)["securityContext"] = {
            "seccompProfile": {"type": "Localhost", "localhostRef": "profiles/web"}
        }
        _, _, found = rules([before], [after])
        self.assertEqual(found, set())

    def test_pod_profile_removed_but_container_confines_clean(self):
        before, after = deployment(), deployment()
        pod_sc(before)["seccompProfile"] = {"type": "RuntimeDefault"}
        for d in (before, after):
            container(d)["securityContext"] = {
                "seccompProfile": {"type": "RuntimeDefault"}
            }
        _, _, found = rules([before], [after])
        self.assertEqual(found, set())

    def test_adding_runtime_default_clean(self):
        after = deployment()
        pod_sc(after)["seccompProfile"] = {"type": "RuntimeDefault"}
        container(after)["securityContext"] = {
            "appArmorProfile": {"type": "RuntimeDefault"}
        }
        _, _, found = rules([deployment()], [after])
        self.assertEqual(found, set())

    def test_unchanged_profiles_clean(self):
        before, after = deployment(), deployment()
        for d in (before, after):
            pod_sc(d)["seccompProfile"] = {"type": "RuntimeDefault"}
        _, _, found = rules([before], [after])
        self.assertEqual(found, set())


def resource_quota(hard=None):
    return {
        "apiVersion": "v1",
        "kind": "ResourceQuota",
        "metadata": {"name": "team-quota", "namespace": "prod"},
        "spec": {
            "hard": hard
            if hard is not None
            else {"limits.cpu": "20", "requests.memory": "64Gi", "pods": "50"}
        },
    }


class TestResourceQuota(unittest.TestCase):
    def test_hard_entry_removed_flagged(self):
        after = resource_quota({"limits.cpu": "20", "requests.memory": "64Gi"})
        _, _, found = rules([resource_quota()], [after])
        self.assertIn("resourcequota-hard-removed", found)

    def test_hard_limit_blowup_flagged(self):
        after = resource_quota(
            {"limits.cpu": "200", "requests.memory": "64Gi", "pods": "50"}
        )
        _, _, found = rules([resource_quota()], [after])
        self.assertIn("resourcequota-hard-blowup", found)

    def test_memory_quantity_blowup_flagged(self):
        after = resource_quota(
            {"limits.cpu": "20", "requests.memory": "512Gi", "pods": "50"}
        )
        _, _, found = rules([resource_quota()], [after])
        self.assertIn("resourcequota-hard-blowup", found)

    def test_count_blowup_flagged(self):
        after = resource_quota(
            {"limits.cpu": "20", "requests.memory": "64Gi", "pods": "250"}
        )
        _, _, found = rules([resource_quota()], [after])
        self.assertIn("resourcequota-hard-blowup", found)

    def test_small_raise_clean(self):
        after = resource_quota(
            {"limits.cpu": "24", "requests.memory": "80Gi", "pods": "60"}
        )
        _, _, found = rules([resource_quota()], [after])
        self.assertEqual(found, set())

    def test_adding_hard_entry_clean(self):
        after = resource_quota(
            {
                "limits.cpu": "20",
                "requests.memory": "64Gi",
                "pods": "50",
                "limits.memory": "128Gi",
            }
        )
        _, _, found = rules([resource_quota()], [after])
        self.assertEqual(found, set())

    def test_unchanged_quota_clean(self):
        _, _, found = rules([resource_quota()], [resource_quota()])
        self.assertEqual(found, set())


class TestHostNamespaces(unittest.TestCase):
    def _with_pod_field(self, field, value):
        d = deployment()
        d["spec"]["template"]["spec"][field] = value
        return d

    def test_host_pid_ipc_and_share_process_namespace_flagged_on_flip(self):
        for field, expected_rule, expected_sev in (
            ("hostPID", "host-pid-enabled", "high"),
            ("hostIPC", "host-ipc-enabled", "high"),
            ("shareProcessNamespace", "share-process-namespace-enabled", "medium"),
        ):
            with self.subTest(field=field):
                F, _, found = rules([deployment()], [self._with_pod_field(field, True)])
                self.assertIn(expected_rule, found)
                matched = [item for item in F.items if item["rule"] == expected_rule]
                self.assertEqual(matched[0]["severity"], expected_sev)

    def test_already_true_or_disabled_stays_clean(self):
        for field in ("hostPID", "hostIPC", "shareProcessNamespace"):
            with self.subTest(field=field):
                already = self._with_pod_field(field, True)
                disabled = self._with_pod_field(field, False)
                _, _, stay_true = rules([already], [already])
                _, _, turn_off = rules([already], [disabled])
                self.assertEqual(stay_true, set())
                self.assertEqual(turn_off, set())

    def test_unchanged_and_pinned_image_bump_stay_clean(self):
        _, _, unchanged = rules([deployment()], [deployment()])
        self.assertEqual(unchanged, set())
        bumped = deployment()
        container(bumped)["image"] = "registry.example.com/web:1.0.1"
        _, _, bump_rules = rules([deployment()], [bumped])
        self.assertEqual(bump_rules, {"image-change"})


def limit_range(entries=None):
    return {
        "apiVersion": "v1",
        "kind": "LimitRange",
        "metadata": {"name": "team-limits", "namespace": "prod"},
        "spec": {
            "limits": entries
            if entries is not None
            else [
                {
                    "type": "Container",
                    "default": {"cpu": "500m", "memory": "512Mi"},
                    "defaultRequest": {"cpu": "100m", "memory": "128Mi"},
                    "max": {"cpu": "2", "memory": "4Gi"},
                },
                {"type": "Pod", "max": {"cpu": "4"}},
            ]
        },
    }


class TestLimitRange(unittest.TestCase):
    def test_entry_removed_flagged_high(self):
        after = limit_range([{"type": "Pod", "max": {"cpu": "4"}}])
        F, _, found = rules([limit_range()], [after])
        self.assertIn("limitrange-entry-removed", found)
        matched = [i for i in F.items if i["rule"] == "limitrange-entry-removed"]
        self.assertEqual(matched[0]["severity"], "high")

    def test_max_removed_and_blowup_flagged(self):
        entries = limit_range()["spec"]["limits"]
        entries[0]["max"] = {"cpu": "16"}  # 8x raise, memory ceiling gone
        _, _, found = rules([limit_range()], [limit_range(entries)])
        self.assertIn("limitrange-max-blowup", found)
        self.assertIn("limitrange-max-removed", found)

    def test_default_and_default_request_removed_flagged(self):
        entries = limit_range()["spec"]["limits"]
        del entries[0]["default"]
        entries[0]["defaultRequest"] = {"cpu": "100m"}
        _, _, found = rules([limit_range()], [limit_range(entries)])
        self.assertIn("limitrange-default-removed", found)

    def test_small_raise_and_unchanged_clean(self):
        entries = limit_range()["spec"]["limits"]
        entries[0]["max"] = {"cpu": "3", "memory": "6Gi"}
        _, _, found = rules([limit_range()], [limit_range(entries)])
        self.assertEqual(found, set())
        _, _, unchanged = rules([limit_range()], [limit_range()])
        self.assertEqual(unchanged, set())


class TestPodSpecFields(unittest.TestCase):
    def _with(self, fields):
        d = deployment()
        d["spec"]["template"]["spec"].update(fields)
        return d

    def test_dns_policy_away_from_cluster_first_flagged(self):
        for after_value in ("Default", "None"):
            with self.subTest(after=after_value):
                _, _, found = rules(
                    [self._with({"dnsPolicy": "ClusterFirst"})],
                    [self._with({"dnsPolicy": after_value})],
                )
                self.assertIn("dns-policy-change", found)
        # Unset means ClusterFirst, so setting Default from unset fires too.
        _, _, found = rules([deployment()], [self._with({"dnsPolicy": "Default"})])
        self.assertIn("dns-policy-change", found)

    def test_dns_policy_noop_removal_clean(self):
        _, _, found = rules([self._with({"dnsPolicy": "ClusterFirst"})], [deployment()])
        self.assertEqual(found, set())

    def test_runtime_class_removed_or_changed_flagged(self):
        before = self._with({"runtimeClassName": "gvisor"})
        _, _, removed = rules([before], [deployment()])
        self.assertIn("runtime-class-change", removed)
        _, _, changed = rules([before], [self._with({"runtimeClassName": "runc"})])
        self.assertIn("runtime-class-change", changed)
        _, _, added = rules([deployment()], [before])
        self.assertEqual(added, set())

    def test_priority_class_removed_and_system_lowered_flagged(self):
        _, _, removed = rules(
            [self._with({"priorityClassName": "high-priority"})], [deployment()]
        )
        self.assertIn("priority-class-removed", removed)
        _, _, lowered = rules(
            [self._with({"priorityClassName": "system-cluster-critical"})],
            [self._with({"priorityClassName": "low-priority"})],
        )
        self.assertIn("priority-class-lowered", lowered)

    def test_unchanged_fields_clean(self):
        fields = {
            "dnsPolicy": "ClusterFirst",
            "runtimeClassName": "gvisor",
            "priorityClassName": "high-priority",
        }
        _, _, found = rules([self._with(fields)], [self._with(fields)])
        self.assertEqual(found, set())


class TestTopologySpreadAndShutdown(unittest.TestCase):
    def _with(self, fields, prestop=False):
        d = deployment()
        d["spec"]["template"]["spec"].update(fields)
        if prestop:
            container(d)["lifecycle"] = {
                "preStop": {"exec": {"command": ["/bin/sh", "-c", "sleep 10"]}}
            }
        return d

    def _spread(self, key="topology.kubernetes.io/zone", skew=1, when="DoNotSchedule"):
        return [{"maxSkew": skew, "topologyKey": key, "whenUnsatisfiable": when}]

    def test_topology_spread_entry_removed_flagged(self):
        before = self._with({"topologySpreadConstraints": self._spread()})
        _, _, found = rules([before], [deployment()])
        self.assertIn("topology-spread-removed", found)

    def test_topology_spread_schedule_anyway_flagged(self):
        before = self._with({"topologySpreadConstraints": self._spread()})
        for after_entry in (
            self._spread(when="ScheduleAnyway"),
            [{"maxSkew": 1, "topologyKey": "topology.kubernetes.io/zone"}],
        ):
            with self.subTest(after=after_entry):
                after = self._with({"topologySpreadConstraints": after_entry})
                _, _, found = rules([before], [after])
                self.assertIn("topology-spread-schedule-anyway", found)

    def test_topology_spread_max_skew_sharp_raise_flagged(self):
        before = self._with({"topologySpreadConstraints": self._spread(skew=1)})
        after = self._with({"topologySpreadConstraints": self._spread(skew=10)})
        _, _, found = rules([before], [after])
        self.assertIn("topology-spread-max-skew-raised", found)

    def test_termination_grace_period_sharp_cut_flagged(self):
        before = self._with({"terminationGracePeriodSeconds": 60})
        for after_value in (0, 5):
            with self.subTest(after=after_value):
                after = self._with({"terminationGracePeriodSeconds": after_value})
                _, _, found = rules([before], [after])
                self.assertIn("termination-grace-period-cut", found)
        # Unset means the 30s default, so setting 5 from unset fires too.
        _, _, found = rules(
            [deployment()], [self._with({"terminationGracePeriodSeconds": 5})]
        )
        self.assertIn("termination-grace-period-cut", found)

    def test_prestop_hook_removed_flagged(self):
        before = self._with({}, prestop=True)
        _, _, found = rules([before], [deployment()])
        self.assertIn("prestop-hook-removed", found)
        _, _, added = rules([deployment()], [before])
        self.assertEqual(added, set())

    def test_small_trims_and_unchanged_clean(self):
        fields = {
            "topologySpreadConstraints": self._spread(skew=1),
            "terminationGracePeriodSeconds": 60,
        }
        after_fields = {
            "topologySpreadConstraints": self._spread(skew=2),
            "terminationGracePeriodSeconds": 45,
        }
        _, _, found = rules(
            [self._with(fields, prestop=True)],
            [self._with(after_fields, prestop=True)],
        )
        self.assertEqual(found, set())
        _, _, unchanged = rules(
            [self._with(fields, prestop=True)], [self._with(fields, prestop=True)]
        )
        self.assertEqual(unchanged, set())


class TestPullPolicyAndDnsOverrides(unittest.TestCase):
    def _with(self, pod_fields=None, container_fields=None):
        d = deployment()
        if pod_fields:
            d["spec"]["template"]["spec"].update(pod_fields)
        if container_fields:
            container(d).update(container_fields)
        return d

    def test_pull_policy_weakening_flagged(self):
        for before, after in (
            ("Always", "IfNotPresent"),
            ("Always", "Never"),
            ("IfNotPresent", "Never"),
        ):
            with self.subTest(before=before, after=after):
                _, _, found = rules(
                    [self._with(container_fields={"imagePullPolicy": before})],
                    [self._with(container_fields={"imagePullPolicy": after})],
                )
                self.assertIn("image-pull-policy-weakened", found)
        # Removing an explicit Always on a pinned tag weakens to the
        # IfNotPresent default, so it fires too.
        _, _, found = rules(
            [self._with(container_fields={"imagePullPolicy": "Always"})],
            [deployment()],
        )
        self.assertIn("image-pull-policy-weakened", found)

    def test_pull_policy_strengthening_and_digest_clean(self):
        _, _, found = rules(
            [self._with(container_fields={"imagePullPolicy": "IfNotPresent"})],
            [self._with(container_fields={"imagePullPolicy": "Always"})],
        )
        self.assertEqual(found, set())
        # Digest-pinned: weakening to IfNotPresent is safe, the cached
        # image is byte-identical. Never still fires (cache-miss pods).
        digest = "registry.example.com/web@sha256:" + "a" * 64
        before = self._with(
            container_fields={"image": digest, "imagePullPolicy": "Always"}
        )
        after = self._with(
            container_fields={"image": digest, "imagePullPolicy": "IfNotPresent"}
        )
        _, _, found = rules([before], [after])
        self.assertEqual(found, set())
        never = self._with(
            container_fields={"image": digest, "imagePullPolicy": "Never"}
        )
        _, _, found = rules([before], [never])
        self.assertIn("image-pull-policy-weakened", found)

    def test_host_aliases_added_or_changed_flagged(self):
        alias = [{"ip": "10.0.0.9", "hostnames": ["payments.prod.svc"]}]
        _, _, found = rules([deployment()], [self._with({"hostAliases": alias})])
        self.assertIn("host-aliases-change", found)
        moved = [{"ip": "10.0.0.10", "hostnames": ["payments.prod.svc"]}]
        _, _, found = rules(
            [self._with({"hostAliases": alias})],
            [self._with({"hostAliases": moved})],
        )
        self.assertIn("host-aliases-change", found)
        # Removal restores normal resolution; unchanged stays clean.
        _, _, found = rules([self._with({"hostAliases": alias})], [deployment()])
        self.assertEqual(found, set())
        _, _, found = rules(
            [self._with({"hostAliases": alias})],
            [self._with({"hostAliases": alias})],
        )
        self.assertEqual(found, set())

    def test_dns_nameservers_change_flagged(self):
        before = self._with({"dnsConfig": {"nameservers": ["10.96.0.10"]}})
        after = self._with({"dnsConfig": {"nameservers": ["8.8.8.8"]}})
        _, _, found = rules([before], [after])
        self.assertIn("dns-nameservers-change", found)
        # Setting nameservers from unset fires too.
        _, _, found = rules([deployment()], [after])
        self.assertIn("dns-nameservers-change", found)
        same = self._with({"dnsConfig": {"nameservers": ["10.96.0.10"]}})
        _, _, found = rules([before], [same])
        self.assertEqual(found, set())


class TestImagePullSecrets(unittest.TestCase):
    def _with(self, entries):
        d = deployment()
        d["spec"]["template"]["spec"]["imagePullSecrets"] = entries
        return d

    def test_image_pull_secret_removal_flagged_medium(self):
        before = self._with([{"name": "private-registry"}])
        after = self._with([])
        findings, _, found = rules([before], [after])
        self.assertIn("image-pull-secret-removed", found)
        finding = next(
            item for item in findings.items
            if item["rule"] == "image-pull-secret-removed"
        )
        self.assertEqual(finding["severity"], "medium")
        self.assertIn("private-registry", finding["evidence"])
        self.assertIn("->", finding["evidence"])

    def test_partial_removal_flags_only_removed_secret(self):
        before = self._with([
            {"name": "registry-a"},
            {"name": "registry-b"},
        ])
        after = self._with([{"name": "registry-b"}])
        findings, _, found = rules([before], [after])
        self.assertIn("image-pull-secret-removed", found)
        finding = next(
            item for item in findings.items
            if item["rule"] == "image-pull-secret-removed"
        )
        self.assertIn("registry-a", finding["evidence"])
        self.assertNotIn("registry-b (removed)", finding["evidence"])

    def test_added_unchanged_and_empty_lists_are_clean(self):
        cases = (
            (self._with([]), self._with([{"name": "private-registry"}])),
            (
                self._with([{"name": "private-registry"}]),
                self._with([{"name": "private-registry"}]),
            ),
            (deployment(), deployment()),
        )
        for before, after in cases:
            with self.subTest(before=before, after=after):
                _, _, found = rules([before], [after])
                self.assertNotIn("image-pull-secret-removed", found)
