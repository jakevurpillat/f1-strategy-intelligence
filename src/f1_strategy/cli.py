from __future__ import annotations

import argparse
from pathlib import Path

from f1_strategy.config.settings import AppConfig, load_config
from f1_strategy.ingestion.corpus import (
    build_corpus,
    discover_corpus_sessions,
    ingest_corpus,
    write_corpus_coverage_report,
)
from f1_strategy.ingestion.pipeline import IngestionPipeline, ensure_paths, ingest_from_config
from f1_strategy.modeling.baselines import evaluate_baselines
from f1_strategy.modeling.dataset import (
    build_model_dataset,
    validate_model_dataset,
    write_eligibility_report,
)
from f1_strategy.modeling.phase3b import (
    audit_features,
    benchmark_report,
    evaluate_model,
    explain_model,
    run_ablations,
    train_boosted,
    tune_boosted,
    validate_model_artifacts,
)
from f1_strategy.modeling.phase3c import (
    audit_lightgbm_failure,
    audit_tuning_objective,
    create_holdout_manifest,
    evaluate_fresh_holdout,
    evaluate_robustness,
    validate_phase3c_artifacts,
)
from f1_strategy.release import run_demo, verify_release, write_release_manifest
from f1_strategy.simulation.phase4b import (
    build_phase4b_dataset,
    run_accounting_oracle,
    run_candidate_support_audit,
    run_competitor_replay_validation,
    run_error_decomposition,
    run_fallback_audit,
    run_fresh_holdout_replay,
    run_pit_loss_validation,
    run_ranking_stability,
    run_rejoin_evaluation,
    run_rollout_comparison,
    run_traffic_sensitivity,
    run_uncertainty_validation,
    write_time_specification,
)
from f1_strategy.simulation.phase4c import (
    run_candidate_feasibility_audit,
    run_component_gate_report,
    run_counterfactual_rejoin_evaluation,
    run_fallback_classification,
    run_frozen_model_feature_parity,
    run_pit_loss_estimator_evaluation,
    run_pit_loss_outlier_audit,
    run_pit_transition_reconciliation,
    run_recursive_ablations,
    run_recursive_state_audit,
    run_rejoin_oracle_evaluation,
    run_teacher_forced_parity,
    run_uncertainty_calibration,
    validate_phase4c_artifacts,
    write_lap_type_policy,
)
from f1_strategy.simulation.simulator import (
    backtest_simulator,
    build_simulation_dataset,
    evaluate_pit_loss,
    evaluate_untouched_simulator_test,
    run_strategy_simulation,
    validate_simulation_dataset,
    validate_simulator_artifacts,
)
from f1_strategy.utils.logging import configure_logging
from f1_strategy.validation.quality import validate_processed
from f1_strategy.warehouse.builder import build_warehouse
from f1_strategy.warehouse.marts import build_marts, run_mart_tests


def _config_from_args(args: argparse.Namespace) -> AppConfig:
    config = load_config(Path(args.config))
    configure_logging(config.logging.log_level)
    ensure_paths(config)
    return config


def cmd_ingest(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    session = ingest_from_config(config, force=args.force)
    print(f"Ingested session_key={session.session_key} meeting_key={session.meeting_key}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    pipeline = IngestionPipeline(config)
    try:
        session = pipeline.discover_session(force=False)
    finally:
        pipeline.close()
    report = validate_processed(config, session)
    print(
        f"Validation report: {report.report_path} "
        f"(fatal={report.fatal_count}, warnings={report.warning_count})"
    )
    return 1 if report.fatal_count else 0


def cmd_build_warehouse(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    pipeline = IngestionPipeline(config)
    try:
        session = pipeline.discover_session(force=False)
    finally:
        pipeline.close()
    path = build_warehouse(config, session)
    print(f"Built warehouse: {path}")
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    session = ingest_from_config(config, force=args.force)
    report = validate_processed(config, session)
    print(
        f"Validation report: {report.report_path} "
        f"(fatal={report.fatal_count}, warnings={report.warning_count})"
    )
    if report.fatal_count:
        return 1
    path = build_warehouse(config, session)
    print(f"Built warehouse: {path}")
    return 0


def cmd_discover_sessions(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    sessions = discover_corpus_sessions(config)
    print(f"Discovered {len(sessions)} sessions")
    for session in sessions:
        print(
            f"{session.season} meeting_key={session.meeting_key} "
            f"session_key={session.session_key} {session.meeting_name}"
        )
    return 0


def cmd_ingest_corpus(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    sessions = ingest_corpus(config, force=args.force)
    failures = [session for session in sessions if session.status != "success"]
    print(f"Ingested corpus sessions={len(sessions)} failures={len(failures)}")
    return 1 if failures and not (config.corpus and config.corpus.continue_on_error) else 0


def cmd_build_corpus(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = build_corpus(config)
    print(f"Built corpus warehouse and marts: {path}")
    return 0


def cmd_corpus_coverage(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = write_corpus_coverage_report(config)
    print(f"Saved corpus coverage report: {path}")
    return 0


def cmd_build_model_dataset(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = build_model_dataset(config)
    print(f"Built model dataset in warehouse: {path}")
    return 0


def cmd_validate_model_dataset(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    failures = validate_model_dataset(config)
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print("Model dataset leakage checks passed")
    return 0


def cmd_audit_eligibility(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = write_eligibility_report(config)
    print(f"Saved eligibility report: {path}")
    return 0


def cmd_evaluate_baselines(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = evaluate_baselines(config)
    print(f"Saved baseline artifacts: {path}")
    return 0


def cmd_benchmark_report(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = benchmark_report(config)
    print(f"Saved benchmark report: {path}")
    return 0


def cmd_audit_features(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = audit_features(config)
    print(f"Saved approved feature manifest: {path}")
    return 0


def cmd_train_boosted(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = train_boosted(config)
    print(f"Saved untuned boosted checkpoint: {path}")
    return 0


def cmd_tune_boosted(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = tune_boosted(config)
    print(f"Saved rolling-origin tuning report: {path}")
    return 0


def cmd_run_ablations(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_ablations(config)
    print(f"Saved feature ablation report: {path}")
    return 0


def cmd_evaluate_model(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = evaluate_model(config)
    print(f"Saved final model evaluation: {path}")
    return 0


def cmd_explain_model(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = explain_model(config)
    print(f"Saved explainability report: {path}")
    return 0


def cmd_validate_model_artifacts(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = validate_model_artifacts(config)
    print(f"Validated model artifacts: {path}")
    return 0


def cmd_phase3c_holdout_manifest(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = create_holdout_manifest(config)
    print(f"Saved Phase 3C holdout manifest: {path}")
    return 0


def cmd_phase3c_audit_lightgbm(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = audit_lightgbm_failure(config)
    print(f"Saved Phase 3C LightGBM failure audit: {path}")
    return 0


def cmd_phase3c_audit_tuning(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = audit_tuning_objective(config)
    print(f"Saved Phase 3C tuning-objective audit: {path}")
    return 0


def cmd_phase3c_evaluate_robustness(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = evaluate_robustness(config)
    print(f"Saved Phase 3C robustness evaluation: {path}")
    return 0


def cmd_phase3c_evaluate_holdout(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = evaluate_fresh_holdout(config)
    print(f"Saved Phase 3C fresh holdout evaluation: {path}")
    return 0


def cmd_phase3c_validate_artifacts(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = validate_phase3c_artifacts(config)
    print(f"Validated Phase 3C artifacts: {path}")
    return 0


def cmd_build_marts(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = build_marts(config)
    print(f"Built marts in warehouse: {path}")
    return 0


def cmd_test_marts(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    results = run_mart_tests(config)
    failed = [result for result in results if not result.passed]
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status} {result.check_name}: {result.detail}")
    return 1 if failed else 0


def cmd_build_simulation_dataset(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = build_simulation_dataset(config)
    print(f"Saved simulation dataset manifest: {path}")
    return 0


def cmd_validate_simulation_dataset(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = validate_simulation_dataset(config)
    print(f"Saved simulation dataset validation: {path}")
    return 0


def cmd_estimate_pit_loss(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = evaluate_pit_loss(config)
    print(f"Saved pit-loss evaluation: {path}")
    return 0


def cmd_simulate_strategy(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_strategy_simulation(
        config,
        session_key=args.session_key,
        driver_number=args.driver_number,
        decision_lap=args.decision_lap,
    )
    print(f"Saved simulator run: {path}")
    return 0


def cmd_backtest_simulator(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = backtest_simulator(config)
    print(f"Saved simulator backtest: {path}")
    return 0


def cmd_evaluate_simulator_test(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = evaluate_untouched_simulator_test(config)
    print(f"Saved untouched simulator-test evaluation: {path}")
    return 0


def cmd_validate_simulator_artifacts(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = validate_simulator_artifacts(config)
    print(f"Validated simulator artifacts: {path}")
    return 0


def cmd_phase4b_time_spec(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = write_time_specification(config)
    print(f"Saved Phase 4B time specification: {path}")
    return 0


def cmd_phase4b_build_dataset(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = build_phase4b_dataset(config)
    print(f"Saved Phase 4B simulation dataset: {path}")
    return 0


def cmd_phase4b_accounting_oracle(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_accounting_oracle(config)
    print(f"Saved historical accounting oracle: {path}")
    return 0


def cmd_phase4b_error_decomposition(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_error_decomposition(config)
    print(f"Saved replay error decomposition: {path}")
    return 0


def cmd_phase4b_rollout_comparison(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_rollout_comparison(config)
    print(f"Saved teacher-forced versus recursive replay report: {path}")
    return 0


def cmd_phase4b_pit_loss_validation(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_pit_loss_validation(config)
    print(f"Saved pit-loss validation report: {path}")
    return 0


def cmd_phase4b_rejoin_evaluation(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_rejoin_evaluation(config)
    print(f"Saved rejoin-position evaluation: {path}")
    return 0


def cmd_phase4b_competitor_validation(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_competitor_replay_validation(config)
    print(f"Saved competitor replay validation: {path}")
    return 0


def cmd_phase4b_candidate_support(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_candidate_support_audit(config)
    print(f"Saved candidate support audit: {path}")
    return 0


def cmd_phase4b_fallback_audit(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_fallback_audit(config)
    print(f"Saved fallback audit: {path}")
    return 0


def cmd_phase4b_traffic_sensitivity(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_traffic_sensitivity(config)
    print(f"Saved traffic sensitivity report: {path}")
    return 0


def cmd_phase4b_uncertainty_validation(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_uncertainty_validation(config)
    print(f"Saved uncertainty validation report: {path}")
    return 0


def cmd_phase4b_ranking_stability(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_ranking_stability(config)
    print(f"Saved strategy ranking stability report: {path}")
    return 0


def cmd_phase4b_fresh_holdout(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_fresh_holdout_replay(config)
    print(f"Saved fresh simulator holdout report: {path}")
    return 0


def cmd_phase4c_feature_parity(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_frozen_model_feature_parity(config)
    print(f"Saved Phase 4C frozen-model feature parity report: {path}")
    return 0


def cmd_phase4c_teacher_forced_parity(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_teacher_forced_parity(config)
    print(f"Saved Phase 4C teacher-forced parity report: {path}")
    return 0


def cmd_phase4c_lap_type_policy(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = write_lap_type_policy(config)
    print(f"Saved Phase 4C lap-type policy: {path}")
    return 0


def cmd_phase4c_recursive_state_audit(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_recursive_state_audit(config)
    print(f"Saved Phase 4C recursive-state audit: {path}")
    return 0


def cmd_phase4c_recursive_ablations(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_recursive_ablations(config)
    print(f"Saved Phase 4C recursive ablation report: {path}")
    return 0


def cmd_phase4c_pit_loss_outliers(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_pit_loss_outlier_audit(config)
    print(f"Saved Phase 4C pit-loss outlier audit: {path}")
    return 0


def cmd_phase4c_pit_loss_estimator(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_pit_loss_estimator_evaluation(config)
    print(f"Saved Phase 4C pit-loss estimator evaluation: {path}")
    return 0


def cmd_phase4c_pit_transition(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_pit_transition_reconciliation(config)
    print(f"Saved Phase 4C pit-transition reconciliation: {path}")
    return 0


def cmd_phase4c_rejoin_oracles(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_rejoin_oracle_evaluation(config)
    print(f"Saved Phase 4C rejoin oracle evaluation: {path}")
    return 0


def cmd_phase4c_counterfactual_rejoin(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_counterfactual_rejoin_evaluation(config)
    print(f"Saved Phase 4C counterfactual rejoin evaluation: {path}")
    return 0


def cmd_phase4c_candidate_feasibility(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_candidate_feasibility_audit(config)
    print(f"Saved Phase 4C candidate feasibility audit: {path}")
    return 0


def cmd_phase4c_fallback_classification(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_fallback_classification(config)
    print(f"Saved Phase 4C fallback classification: {path}")
    return 0


def cmd_phase4c_uncertainty_calibration(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_uncertainty_calibration(config)
    print(f"Saved Phase 4C uncertainty calibration report: {path}")
    return 0


def cmd_phase4c_component_gates(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = run_component_gate_report(config)
    print(f"Saved Phase 4C component gate report: {path}")
    return 0


def cmd_phase4c_validate_artifacts(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    path = validate_phase4c_artifacts(config)
    print(f"Validated Phase 4C artifacts: {path}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    run_demo()
    return 0


def cmd_verify_release(args: argparse.Namespace) -> int:
    if args.config is None:
        args.config = "configs/simulation.yaml"
    config = _config_from_args(args)
    report = verify_release(config)
    return 0 if report["passed"] else 1


def cmd_release_manifest(args: argparse.Namespace) -> int:
    if args.config is None:
        args.config = "configs/simulation.yaml"
    config = _config_from_args(args)
    write_release_manifest(config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="f1-strategy")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, handler in (
        ("ingest", cmd_ingest),
        ("validate", cmd_validate),
        ("build-warehouse", cmd_build_warehouse),
        ("run-all", cmd_run_all),
        ("build-marts", cmd_build_marts),
        ("test-marts", cmd_test_marts),
        ("discover-sessions", cmd_discover_sessions),
        ("ingest-corpus", cmd_ingest_corpus),
        ("build-corpus", cmd_build_corpus),
        ("corpus-coverage", cmd_corpus_coverage),
        ("build-model-dataset", cmd_build_model_dataset),
        ("validate-model-dataset", cmd_validate_model_dataset),
        ("audit-eligibility", cmd_audit_eligibility),
        ("evaluate-baselines", cmd_evaluate_baselines),
        ("benchmark-report", cmd_benchmark_report),
        ("audit-features", cmd_audit_features),
        ("train-boosted", cmd_train_boosted),
        ("tune-boosted", cmd_tune_boosted),
        ("run-ablations", cmd_run_ablations),
        ("evaluate-model", cmd_evaluate_model),
        ("explain-model", cmd_explain_model),
        ("validate-model-artifacts", cmd_validate_model_artifacts),
        ("phase3c-holdout-manifest", cmd_phase3c_holdout_manifest),
        ("phase3c-audit-lightgbm", cmd_phase3c_audit_lightgbm),
        ("phase3c-audit-tuning", cmd_phase3c_audit_tuning),
        ("phase3c-evaluate-robustness", cmd_phase3c_evaluate_robustness),
        ("phase3c-evaluate-holdout", cmd_phase3c_evaluate_holdout),
        ("phase3c-validate-artifacts", cmd_phase3c_validate_artifacts),
        ("build-simulation-dataset", cmd_build_simulation_dataset),
        ("validate-simulation-dataset", cmd_validate_simulation_dataset),
        ("estimate-pit-loss", cmd_estimate_pit_loss),
        ("simulate-strategy", cmd_simulate_strategy),
        ("backtest-simulator", cmd_backtest_simulator),
        ("evaluate-simulator-test", cmd_evaluate_simulator_test),
        ("validate-simulator-artifacts", cmd_validate_simulator_artifacts),
        ("phase4b-time-spec", cmd_phase4b_time_spec),
        ("phase4b-build-dataset", cmd_phase4b_build_dataset),
        ("phase4b-accounting-oracle", cmd_phase4b_accounting_oracle),
        ("phase4b-error-decomposition", cmd_phase4b_error_decomposition),
        ("phase4b-rollout-comparison", cmd_phase4b_rollout_comparison),
        ("phase4b-pit-loss-validation", cmd_phase4b_pit_loss_validation),
        ("phase4b-rejoin-evaluation", cmd_phase4b_rejoin_evaluation),
        ("phase4b-competitor-validation", cmd_phase4b_competitor_validation),
        ("phase4b-candidate-support", cmd_phase4b_candidate_support),
        ("phase4b-fallback-audit", cmd_phase4b_fallback_audit),
        ("phase4b-traffic-sensitivity", cmd_phase4b_traffic_sensitivity),
        ("phase4b-uncertainty-validation", cmd_phase4b_uncertainty_validation),
        ("phase4b-ranking-stability", cmd_phase4b_ranking_stability),
        ("phase4b-fresh-holdout", cmd_phase4b_fresh_holdout),
        ("phase4c-feature-parity", cmd_phase4c_feature_parity),
        ("phase4c-teacher-forced-parity", cmd_phase4c_teacher_forced_parity),
        ("phase4c-lap-type-policy", cmd_phase4c_lap_type_policy),
        ("phase4c-recursive-state-audit", cmd_phase4c_recursive_state_audit),
        ("phase4c-recursive-ablations", cmd_phase4c_recursive_ablations),
        ("phase4c-pit-loss-outliers", cmd_phase4c_pit_loss_outliers),
        ("phase4c-pit-loss-estimator", cmd_phase4c_pit_loss_estimator),
        ("phase4c-pit-transition", cmd_phase4c_pit_transition),
        ("phase4c-rejoin-oracles", cmd_phase4c_rejoin_oracles),
        ("phase4c-counterfactual-rejoin", cmd_phase4c_counterfactual_rejoin),
        ("phase4c-candidate-feasibility", cmd_phase4c_candidate_feasibility),
        ("phase4c-fallback-classification", cmd_phase4c_fallback_classification),
        ("phase4c-uncertainty-calibration", cmd_phase4c_uncertainty_calibration),
        ("phase4c-component-gates", cmd_phase4c_component_gates),
        ("phase4c-validate-artifacts", cmd_phase4c_validate_artifacts),
        ("demo", cmd_demo),
        ("verify-release", cmd_verify_release),
        ("release-manifest", cmd_release_manifest),
    ):
        command = subparsers.add_parser(name)
        if name in {"demo", "verify-release", "release-manifest"}:
            command.add_argument("--config", required=False)
        else:
            command.add_argument("--config", required=True)
        command.add_argument("--force", action="store_true")
        if name == "simulate-strategy":
            command.add_argument("--session-key", required=True, type=int)
            command.add_argument("--driver-number", required=True, type=int)
            command.add_argument("--decision-lap", required=True, type=int)
        command.set_defaults(handler=handler)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
