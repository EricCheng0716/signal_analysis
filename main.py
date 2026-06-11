from pathlib import Path
from src import DataProcessor
from src import SignalAnalyzer

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent / "src"
    raw_file = script_dir / "raw_data" / "Sample Dataset.xlsx"
    processed_file = script_dir / "output" / "processed_data.xlsx"

    data_processor = DataProcessor(raw_file)
    data_processor.execute_remediation()
    analyzer = SignalAnalyzer(processed_file)
    analyzer.run_full_analysis()