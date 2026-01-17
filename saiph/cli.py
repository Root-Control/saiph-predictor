"""CLI interface for Saiph Predictor."""

import sys
from pathlib import Path
import click
from saiph.config import load_config


@click.group()
def main():
    """Saiph Predictor CLI."""
    pass


@main.group()
def lab():
    """Lab commands."""
    pass


@lab.command()
@click.option('--config', required=True, type=click.Path(exists=False), help='Path to lab config YAML')
def validate(config):
    """Validate a lab configuration file."""
    config_path = Path(config)
    
    try:
        lab_config = load_config(config_path)
        click.echo("OK")
        sys.exit(0)
    except FileNotFoundError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()

