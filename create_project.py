#!/usr/bin/env python3
"""
Script to create the uOEDM project structure
"""

import os
import sys
import zipfile
from pathlib import Path

def create_project_structure(base_dir="uoedm-project"):
    """Create the complete project structure"""
    
    # Create directories
    directories = [
        "data",
        "models", 
        "algorithms",
        "experiments",
        "utils",
        "tests"
    ]
    
    for directory in directories:
        os.makedirs(os.path.join(base_dir, directory), exist_ok=True)
        print(f"Created directory: {directory}")
    
    # Create __init__.py files
    init_files = [
        "data/__init__.py",
        "models/__init__.py",
        "algorithms/__init__.py",
        "experiments/__init__.py",
        "utils/__init__.py",
        "tests/__init__.py"
    ]
    
    for init_file in init_files:
        path = os.path.join(base_dir, init_file)
        with open(path, 'w') as f:
            f.write('"""\nModule initialization\n"""\n')
        print(f"Created: {init_file}")
    
    # Copy all the files from the conversation
    # Note: In practice, you would copy the actual file contents here
    # Since we can't write files in this environment, we'll just note what needs to be created
    
    files_to_create = [
        "README.md",
        "requirements.txt",
        "config.py",
        "main.py",
        "data/shanghai_telecom_loader.py",
        "models/network.py",
        "models/uncertainty.py",
        "models/optimization.py",
        "models/migration.py",
        "algorithms/uedm_du.py",
        "algorithms/uedm_ol.py",
        "algorithms/baselines.py",
        "experiments/runner.py",
        "utils/metrics.py",
        "tests/test_basic.py",
        "create_project.py"
    ]
    
    print(f"\nProject structure created in: {base_dir}")
    print(f"\nNext steps:")
    print(f"1. Copy the file contents from the conversation into the corresponding files")
    print(f"2. Install dependencies: pip install -r requirements.txt")
    print(f"3. Run tests: python -m pytest tests/")
    print(f"4. Run main program: python main.py")

def create_zip_file(base_dir="uoedm-project", output_zip="uoedm-project.zip"):
    """Create a zip file of the project"""
    with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(base_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, base_dir)
                zipf.write(file_path, arcname)
    
    print(f"Created zip file: {output_zip}")
    print(f"Size: {os.path.getsize(output_zip) / 1024:.1f} KB")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create uOEDM project structure')
    parser.add_argument('--dir', default='uoedm-project', help='Project directory')
    parser.add_argument('--zip', action='store_true', help='Create zip file')
    parser.add_argument('--output', default='uoedm-project.zip', help='Output zip filename')
    
    args = parser.parse_args()
    
    # Create project structure
    create_project_structure(args.dir)
    
    # Create zip file if requested
    if args.zip:
        create_zip_file(args.dir, args.output)