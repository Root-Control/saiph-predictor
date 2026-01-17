"""CLI interface for Saiph Predictor."""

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
    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except ValueError as e:
        raise click.ClickException(str(e))
    except Exception as e:
        raise click.ClickException(str(e))


@lab.command()
@click.option('--config', required=True, type=click.Path(exists=False), help='Path to lab config YAML')
@click.option('--input', required=True, type=click.Path(exists=True), help='Path to input CSV file')
@click.option('--output', required=True, type=click.Path(exists=False), help='Path to output CSV file')
def label(config, input, output):
    """Label a CSV file using Triple Barrier method."""
    # Lazy imports to avoid dependencies for 'validate' command
    import pandas as pd
    from saiph.labeling.triple_barrier import label_triple_barrier
    
    config_path = Path(config)
    input_path = Path(input)
    output_path = Path(output)
    
    try:
        # Load and validate config
        lab_config = load_config(config_path)
        
        if lab_config.labeler.kind != "triple_barrier":
            raise click.ClickException(
                f"labeler.kind must be 'triple_barrier', got '{lab_config.labeler.kind}'"
            )
        
        cfg = lab_config.labeler.config
        
        # Load CSV
        try:
            df = pd.read_csv(input_path)
        except Exception as e:
            raise click.ClickException(f"Failed to load CSV: {e}")
        
        # Parse ts column if it exists
        if 'ts' in df.columns:
            # Try to parse as numeric first
            if not pd.api.types.is_numeric_dtype(df['ts']):
                # Try to parse as datetime
                try:
                    df['ts'] = pd.to_datetime(df['ts'])
                except (ValueError, TypeError):
                    # Keep as string but this might cause issues later
                    # The labeler will validate and raise appropriate error
                    pass
        
        # Validate required columns before calling labeler
        required_cols = ['ts', 'open', 'high', 'low', 'close']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise click.ClickException(
                f"CSV missing required columns: {missing_cols}. "
                f"Found columns: {list(df.columns)}"
            )
        
        # Run labeler
        try:
            result = label_triple_barrier(df, cfg)
        except ValueError as e:
            # ValueError from labeler validation should be passed through clearly
            raise click.ClickException(f"Labeling validation failed: {e}")
        except Exception as e:
            raise click.ClickException(f"Labeling failed: {e}")
        
        # Merge original data with labels
        output_df = pd.concat([df, result], axis=1)
        
        # Save output CSV
        try:
            output_df.to_csv(output_path, index=False)
            click.echo(f"Labels saved to {output_path}")
        except Exception as e:
            raise click.ClickException(f"Failed to save CSV: {e}")
            
    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except ValueError as e:
        raise click.ClickException(str(e))
    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(str(e))


if __name__ == '__main__':
    main()

