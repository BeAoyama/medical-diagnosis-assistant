"""Main CLI application for the medical diagnosis assistant."""

import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from .agents.orchestrator import DiagnosisOrchestrator
from .config import get_settings
from .models.patient_info import PatientInfo, SeverityLevel

console = Console()


def print_disclaimer() -> None:
    """Print the medical disclaimer."""
    disclaimer = """[bold red]MEDICAL DISCLAIMER[/bold red]

This system is for [bold]INFORMATIONAL PURPOSES ONLY[/bold].

It does [bold]NOT[/bold] provide medical advice, diagnosis, or treatment.

Always consult a qualified healthcare provider for medical concerns.

[bold]In case of emergency, call emergency services (911 in US) immediately.[/bold]

By using this system, you acknowledge that:
• This is not a substitute for professional medical advice
• You should not delay seeking medical care based on this information
• The creators are not responsible for any decisions made based on this output"""

    console.print(Panel(disclaimer, title="[bold yellow]⚠️  IMPORTANT DISCLAIMER[/bold yellow]", border_style="red"))
    console.print()


def print_welcome() -> None:
    """Print welcome message."""
    welcome = """[bold cyan]Medical Multi-Agent Diagnosis Assistant[/bold cyan]

This system uses multiple specialized AI agents to analyze your symptoms
and provide preliminary diagnostic information.

The agents work together to:
• [green]✓[/green] Analyze your symptoms
• [green]✓[/green] Retrieve medical evidence
• [green]✓[/green] Validate findings
• [green]✓[/green] Generate recommendations"""

    console.print(Panel(welcome, title="[bold blue]Welcome[/bold blue]", border_style="blue"))
    console.print()


def collect_patient_info() -> PatientInfo:
    """Collect patient information through interactive prompts."""
    console.print("[bold yellow]Patient Information Collection[/bold yellow]")
    console.print("[dim]Please provide the following information:[/dim]\n")

    # Basic info
    try:
        age = int(Prompt.ask("Age", console=console))
    except ValueError:
        console.print("[red]Invalid age. Using default (30).[/red]")
        age = 30

    gender = Prompt.ask(
        "Gender",
        choices=["male", "female", "other", "prefer not to say"],
        default="prefer not to say",
        console=console,
    )

    # Symptoms
    console.print("\n[bold]Symptoms[/bold]")
    console.print("[dim]Enter your symptoms, one per line. Press Enter twice when done.[/dim]\n")

    symptoms = []
    while True:
        symptom = Prompt.ask("  Symptom", default="", console=console)
        if not symptom:
            if len(symptoms) == 0:
                console.print("[red]Please enter at least one symptom.[/red]")
                continue
            break
        symptoms.append(symptom)

    duration = Prompt.ask("\nHow long have you had these symptoms?", console=console)

    # Severity
    console.print("\n[bold]Severity Assessment[/bold]")
    console.print("[dim]How would you rate the overall severity?[/dim]")
    severity = Prompt.ask(
        "Severity level",
        choices=[s.value for s in SeverityLevel],
        default=SeverityLevel.MODERATE.value,
        console=console,
    )

    # Medical history (optional)
    console.print("\n[bold]Additional Information (Optional)[/bold]")
    console.print("[dim]Press Enter to skip any optional field.[/dim]\n")

    medical_history = []
    console.print("Medical history (conditions, past diagnoses):")
    console.print("[dim]Enter one per line, press Enter twice when done, or just Enter to skip.[/dim]")
    while True:
        history = Prompt.ask("  Condition", default="", console=console)
        if not history:
            break
        medical_history.append(history)

    medications = []
    console.print("\nCurrent medications:")
    console.print("[dim]Enter one per line, press Enter twice when done, or just Enter to skip.[/dim]")
    while True:
        med = Prompt.ask("  Medication", default="", console=console)
        if not med:
            break
        medications.append(med)

    allergies = []
    console.print("\nKnown allergies:")
    console.print("[dim]Enter one per line, press Enter twice when done, or just Enter to skip.[/dim]")
    while True:
        allergy = Prompt.ask("  Allergy", default="", console=console)
        if not allergy:
            break
        allergies.append(allergy)

    notes = Prompt.ask("\nAny additional notes or context?", default="", console=console)

    return PatientInfo(
        age=age,
        gender=gender,
        symptoms=symptoms,
        symptom_duration=duration,
        medical_history=medical_history,
        medications=medications,
        allergies=allergies,
        additional_notes=notes,
        severity=SeverityLevel(severity),
    )


def display_summary(patient_info: PatientInfo) -> None:
    """Display a summary of collected information."""
    table = Table(title="Patient Information Summary", border_style="blue")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Age", str(patient_info.age))
    table.add_row("Gender", patient_info.gender)
    table.add_row("Severity", f"[{get_severity_color(patient_info.severity)}]{patient_info.severity.value}[/]")

    symptoms_text = "\n".join(f"  • {s}" for s in patient_info.symptoms[:5])
    if len(patient_info.symptoms) > 5:
        symptoms_text += f"\n  ... and {len(patient_info.symptoms) - 5} more"
    table.add_row("Symptoms", symptoms_text)
    table.add_row("Duration", patient_info.symptom_duration)

    if patient_info.medical_history:
        table.add_row("Medical History", "\n".join(f"  • {h}" for h in patient_info.medical_history[:3]))
    if patient_info.medications:
        table.add_row("Medications", "\n".join(f"  • {m}" for m in patient_info.medications[:3]))
    if patient_info.allergies:
        table.add_row("Allergies", "\n".join(f"  • {a}" for a in patient_info.allergies))

    console.print(table)
    console.print()


def get_severity_color(severity: SeverityLevel) -> str:
    """Get color code for severity level."""
    colors = {
        SeverityLevel.MILD: "green",
        SeverityLevel.MODERATE: "yellow",
        SeverityLevel.SEVERE: "orange",
        SeverityLevel.EMERGENCY: "red",
    }
    return colors.get(severity, "white")


async def run_diagnosis(patient_info: PatientInfo) -> None:
    """Run the diagnosis workflow."""
    console.print("[bold cyan]Running Multi-Agent Diagnosis...[/bold cyan]\n")

    with console.status("[bold green]Processing...[/bold green]") as status:
        orchestrator = DiagnosisOrchestrator()

        try:
            report = await orchestrator.diagnose(patient_info)
            console.print("[green]✓[/green] Diagnosis complete!\n")

            # Display the report
            console.print(report.format_for_display())

        except RuntimeError as e:
            console.print(f"[red]Diagnosis failed: {str(e)}[/red]")
            console.print("\n[yellow]Please try again or consult a healthcare provider directly.[/yellow]")


def main() -> int:
    """Main entry point for the CLI application."""
    # Load environment variables
    env_path = Path.cwd() / ".env"
    load_dotenv(dotenv_path=env_path)

    # Validate settings
    try:
        settings = get_settings()
        if not settings.anthropic_api_key or settings.anthropic_api_key == "your_api_key_here":
            console.print("[red]Error: ANTHROPIC_API_KEY not configured![/red]")
            console.print("\nPlease set up your API key:")
            console.print("1. Copy '.env.example' to '.env'")
            console.print("2. Add your Anthropic API key to the .env file")
            return 1
    except Exception as e:
        console.print(f"[red]Configuration error: {str(e)}[/red]")
        return 1

    # Print welcome and disclaimer
    console.clear()
    print_welcome()
    print_disclaimer()

    # Confirm understanding
    confirm = Prompt.ask(
        "Do you understand and accept this disclaimer?",
        choices=["yes", "no"],
        default="no",
        console=console,
    )

    if confirm.lower() != "yes":
        console.print("[yellow]Diagnosis cancelled. Please consult a healthcare provider.[/yellow]")
        return 0

    # Collect patient information
    patient_info = collect_patient_info()

    # Display summary
    display_summary(patient_info)

    # Confirm to proceed
    proceed = Prompt.ask(
        "\nProceed with diagnosis?",
        choices=["yes", "no"],
        default="yes",
        console=console,
    )

    if proceed.lower() != "yes":
        console.print("[yellow]Diagnosis cancelled.[/yellow]")
        return 0

    # Run diagnosis
    console.print()
    asyncio.run(run_diagnosis(patient_info))

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n\n[yellow]Diagnosis interrupted by user.[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[red]Unexpected error: {str(e)}[/red]")
        sys.exit(1)
