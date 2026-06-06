from __future__ import annotations

import argparse
from pathlib import Path

from worldcup_jepa.config.settings import Settings
from worldcup_jepa.db.session import Database
from worldcup_jepa.ingestion.ingest_fixtures import ingest_fixtures
from worldcup_jepa.ingestion.ingest_injuries import ingest_injuries
from worldcup_jepa.ingestion.ingest_lineups import ingest_fixture_lineups
from worldcup_jepa.ingestion.ingest_player_stats import ingest_fixture_player_stats
from worldcup_jepa.ingestion.ingest_players import ingest_players_for_team
from worldcup_jepa.ingestion.ingest_squads import ingest_squads
from worldcup_jepa.ingestion.ingest_standings import ingest_standings
from worldcup_jepa.ingestion.ingest_statistics import ingest_fixture_statistics
from worldcup_jepa.normalization.persist_fixtures import (
    persist_all_registered_fixture_payloads,
)
from worldcup_jepa.normalization.persist_injuries import (
    persist_all_registered_injuries_payloads,
)
from worldcup_jepa.normalization.persist_lineups import (
    persist_all_registered_lineups_payloads,
)
from worldcup_jepa.normalization.persist_player_stats import (
    persist_all_registered_player_stats_payloads,
)
from worldcup_jepa.normalization.persist_players import (
    persist_all_registered_players_payloads,
)
from worldcup_jepa.normalization.persist_squads import (
    persist_all_registered_squads_payloads,
)
from worldcup_jepa.normalization.persist_statistics import (
    persist_all_registered_statistics_payloads,
)
from worldcup_jepa.normalization.persist_standings import (
    persist_all_registered_standings_payloads,
)
from worldcup_jepa.training_data.generate_samples import (
    generate_training_sample,
    generate_training_samples,
    persist_training_sample,
    write_training_sample,
)
from worldcup_jepa.utils import slugify


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="worldcup-jepa")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init-db")

    ingest = subparsers.add_parser("ingest-fixtures")
    ingest.add_argument("--from-date", required=True)
    ingest.add_argument("--to-date", required=True)
    ingest.add_argument("--league")
    ingest.add_argument("--season")

    ingest_players = subparsers.add_parser("ingest-players")
    ingest_players.add_argument("--team-id", required=True)
    ingest_players.add_argument("--season", required=True)

    ingest_lineups = subparsers.add_parser("ingest-lineups")
    ingest_lineups.add_argument("--fixture-id", required=True)

    ingest_injuries_cmd = subparsers.add_parser("ingest-injuries")
    ingest_injuries_cmd.add_argument("--fixture-id")
    ingest_injuries_cmd.add_argument("--league")
    ingest_injuries_cmd.add_argument("--season")
    ingest_injuries_cmd.add_argument("--team-id")
    ingest_injuries_cmd.add_argument("--player-id")
    ingest_injuries_cmd.add_argument("--date")

    ingest_statistics = subparsers.add_parser("ingest-statistics")
    ingest_statistics.add_argument("--fixture-id", required=True)

    ingest_player_stats_cmd = subparsers.add_parser("ingest-player-stats")
    ingest_player_stats_cmd.add_argument("--fixture-id", required=True)
    ingest_player_stats_cmd.add_argument("--team-id")

    ingest_squads_cmd = subparsers.add_parser("ingest-squads")
    ingest_squads_cmd.add_argument("--team-id")
    ingest_squads_cmd.add_argument("--player-id")

    ingest_standings_cmd = subparsers.add_parser("ingest-standings")
    ingest_standings_cmd.add_argument("--league", required=True)
    ingest_standings_cmd.add_argument("--season", required=True)
    ingest_standings_cmd.add_argument("--team")

    subparsers.add_parser("normalize-fixtures")
    subparsers.add_parser("normalize-injuries")
    subparsers.add_parser("normalize-player-stats")
    subparsers.add_parser("normalize-players")
    subparsers.add_parser("normalize-squads")
    subparsers.add_parser("normalize-lineups")
    subparsers.add_parser("normalize-statistics")
    subparsers.add_parser("normalize-standings")
    subparsers.add_parser("normalize-all")

    generate = subparsers.add_parser("generate-sample")
    generate.add_argument("--match-id", required=True)
    generate.add_argument("--output")

    generate_batch = subparsers.add_parser("generate-samples")
    generate_batch.add_argument("--competition-id")
    generate_batch.add_argument("--from-kickoff-at")
    generate_batch.add_argument("--to-kickoff-at")
    generate_batch.add_argument("--limit", type=int)
    generate_batch.add_argument("--output-dir")

    local_experiment = subparsers.add_parser("run-local-experiment")
    local_experiment.add_argument("--competition-id")
    local_experiment.add_argument("--from-kickoff-at")
    local_experiment.add_argument("--to-kickoff-at")
    local_experiment.add_argument("--sample-limit", type=int)
    local_experiment.add_argument("--output-dir")
    local_experiment.add_argument("--jepa-epochs", type=int, default=10)
    local_experiment.add_argument("--decoder-epochs", type=int, default=10)
    local_experiment.add_argument("--batch-size", type=int, default=16)
    local_experiment.add_argument("--latent-dim", type=int, default=128)
    local_experiment.add_argument("--hidden-dim", type=int, default=256)
    local_experiment.add_argument("--num-layers", type=int, default=2)
    local_experiment.add_argument("--num-heads", type=int, default=4)
    local_experiment.add_argument("--mlp-ratio", type=int, default=4)
    local_experiment.add_argument("--dropout", type=float, default=0.1)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    settings.ensure_directories()
    database = Database(settings.database_path)

    if args.command == "init-db":
        database.initialize()
        print(f"Initialized {settings.database_path}")
        return

    if args.command == "ingest-fixtures":
        refs = ingest_fixtures(
            settings=settings,
            date_from=args.from_date,
            date_to=args.to_date,
            league=args.league,
            season=args.season,
            database=database,
        )
        print(f"Stored {len(refs)} raw fixture payloads")
        return

    if args.command == "ingest-players":
        ref = ingest_players_for_team(
            settings=settings,
            team_id=args.team_id,
            season=args.season,
            database=database,
        )
        print(f"Stored raw players payload at {ref.payload_path}")
        return

    if args.command == "ingest-lineups":
        ref = ingest_fixture_lineups(
            settings=settings,
            fixture_id=args.fixture_id,
            database=database,
        )
        print(f"Stored raw lineups payload at {ref.payload_path}")
        return

    if args.command == "ingest-injuries":
        ref = ingest_injuries(
            settings=settings,
            fixture_id=args.fixture_id,
            league=args.league,
            season=args.season,
            team_id=args.team_id,
            player_id=args.player_id,
            date=args.date,
            database=database,
        )
        print(f"Stored raw injuries payload at {ref.payload_path}")
        return

    if args.command == "ingest-statistics":
        ref = ingest_fixture_statistics(
            settings=settings,
            fixture_id=args.fixture_id,
            database=database,
        )
        print(f"Stored raw statistics payload at {ref.payload_path}")
        return

    if args.command == "ingest-player-stats":
        ref = ingest_fixture_player_stats(
            settings=settings,
            fixture_id=args.fixture_id,
            team_id=args.team_id,
            database=database,
        )
        print(f"Stored raw player stats payload at {ref.payload_path}")
        return

    if args.command == "ingest-squads":
        ref = ingest_squads(
            settings=settings,
            team_id=args.team_id,
            player_id=args.player_id,
            database=database,
        )
        print(f"Stored raw squads payload at {ref.payload_path}")
        return

    if args.command == "ingest-standings":
        ref = ingest_standings(
            settings=settings,
            league=args.league,
            season=args.season,
            team=args.team,
            database=database,
        )
        print(f"Stored raw standings payload at {ref.payload_path}")
        return

    if args.command == "normalize-fixtures":
        summary = persist_all_registered_fixture_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw fixture payloads into "
            f"{summary.competition_count} competition rows, "
            f"{summary.team_count} team rows, and "
            f"{summary.match_count} match rows"
        )
        return

    if args.command == "normalize-injuries":
        summary = persist_all_registered_injuries_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw injuries payloads into "
            f"{summary.team_count} team rows, "
            f"{summary.player_count} player rows, and "
            f"{summary.availability_count} availability rows"
        )
        return

    if args.command == "normalize-player-stats":
        summary = persist_all_registered_player_stats_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw player stats payloads into "
            f"{summary.team_count} team rows, "
            f"{summary.player_count} player rows, and "
            f"{summary.player_match_stat_count} player match stat rows"
        )
        return

    if args.command == "normalize-players":
        summary = persist_all_registered_players_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw player payloads into "
            f"{summary.team_count} team rows and "
            f"{summary.player_count} player rows"
        )
        return

    if args.command == "normalize-squads":
        summary = persist_all_registered_squads_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw squads payloads into "
            f"{summary.team_count} team rows, "
            f"{summary.player_count} player rows, and "
            f"{summary.squad_membership_count} squad membership rows"
        )
        return

    if args.command == "normalize-lineups":
        summary = persist_all_registered_lineups_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw lineup payloads into "
            f"{summary.team_count} team rows, "
            f"{summary.player_count} player rows, and "
            f"{summary.appearance_count} appearance rows"
        )
        return

    if args.command == "normalize-statistics":
        summary = persist_all_registered_statistics_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw statistics payloads into "
            f"{summary.team_count} team rows and "
            f"{summary.stat_count} team match stat rows"
        )
        return

    if args.command == "normalize-standings":
        summary = persist_all_registered_standings_payloads(database)
        print(
            "Normalized "
            f"{summary.raw_payload_count} raw standings payloads into "
            f"{summary.competition_count} competition rows, "
            f"{summary.team_count} team rows, and "
            f"{summary.standings_count} standings rows"
        )
        return

    if args.command == "normalize-all":
        fixture_summary = persist_all_registered_fixture_payloads(database)
        injuries_summary = persist_all_registered_injuries_payloads(database)
        player_stats_summary = persist_all_registered_player_stats_payloads(database)
        player_summary = persist_all_registered_players_payloads(database)
        squad_summary = persist_all_registered_squads_payloads(database)
        lineup_summary = persist_all_registered_lineups_payloads(database)
        statistics_summary = persist_all_registered_statistics_payloads(database)
        standings_summary = persist_all_registered_standings_payloads(database)
        print(
            "Normalized all raw payloads: "
            f"{fixture_summary.match_count} matches, "
            f"{injuries_summary.availability_count} availability records, "
            f"{player_stats_summary.player_match_stat_count} player match stats, "
            f"{player_summary.player_count} players, "
            f"{squad_summary.squad_membership_count} squad memberships, "
            f"{lineup_summary.appearance_count} appearances, "
            f"{statistics_summary.stat_count} team match stats, "
            f"{standings_summary.standings_count} standings rows"
        )
        return

    if args.command == "generate-sample":
        sample = generate_training_sample(database, args.match_id)
        persist_training_sample(database, sample)
        output = args.output
        if output:
            write_training_sample(output, sample)
        else:
            default_output = Path(settings.training_samples_dir) / (
                f"{slugify(sample.sample_id)}.json"
            )
            write_training_sample(default_output, sample)
        print(f"Generated {sample.sample_id}")
        return

    if args.command == "generate-samples":
        output_dir = args.output_dir or settings.training_samples_dir
        result = generate_training_samples(
            database,
            competition_id=args.competition_id,
            from_kickoff_at=args.from_kickoff_at,
            to_kickoff_at=args.to_kickoff_at,
            limit=args.limit,
            output_dir=output_dir,
        )
        print(f"Generated {result.count} training samples")
        return

    if args.command == "run-local-experiment":
        from worldcup_jepa.experiments.local_experiment import (
            LocalExperimentConfig,
            run_local_experiment,
        )
        from worldcup_jepa.training.train_decoders import DecoderTrainingConfig
        from worldcup_jepa.training.train_jepa import JepaTrainingConfig

        jepa_config = JepaTrainingConfig(
            batch_size=args.batch_size,
            epochs=args.jepa_epochs,
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            dropout=args.dropout,
        )
        decoder_config = DecoderTrainingConfig(
            latent_dim=args.latent_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            epochs=args.decoder_epochs,
            batch_size=args.batch_size,
        )
        result = run_local_experiment(
            settings=settings,
            database=database,
            config=LocalExperimentConfig(
                competition_id=args.competition_id,
                from_kickoff_at=args.from_kickoff_at,
                to_kickoff_at=args.to_kickoff_at,
                sample_limit=args.sample_limit,
                output_dir=args.output_dir,
                jepa_config=jepa_config,
                decoder_config=decoder_config,
            ),
        )
        message = f"Ran local experiment on {result.sample_count} samples"
        if result.jepa_history:
            message += f"; final JEPA total={result.jepa_history[-1]['total']:.4f}"
        if result.decoder_history:
            message += (
                f"; final decoder total={result.decoder_history[-1]['total']:.4f}"
            )
        if result.evaluation is not None:
            message += (
                f"; holdout acc={result.evaluation['wdl_accuracy']:.4f}"
                f"; holdout nll={result.evaluation['wdl_nll']:.4f}"
            )
        if result.rollout is not None:
            message += f"; rollout steps={result.rollout['step_count']}"
        print(message)
        return

    raise RuntimeError(f"Unhandled command {args.command!r}")
