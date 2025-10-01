# main.py
"""
Protein Ensemble VAE - Main Training and Analysis Pipeline
Updated to use modular components
"""
import os
import argparse
import torch

from models import HierCVAE, create_data_loaders, train_model, save_checkpoint, set_seed
from scripts.visualize import plot_training_metrics, create_pymol_files, analyze_model_predictions, generate_conformer_ensemble
from scripts.data_loader import ProteinEnsembleDataset
from scripts.conformer_viz import plot_3d_conformer_matplotlib, create_pymol_html, create_pdb_file
from scripts.visualize import extract_sequence_from_dataset

def train_vae():
    """Train the VAE model using modular components."""
    # Default training arguments
    class Args:
        def __init__(self):
            self.manifest_train = "data/train_manifest.csv"  # Update with actual path
            self.manifest_val = "data/val_manifest.csv"      # Update with actual path
            self.batch_size = 16
            self.epochs = 50  # Reduced for testing
            self.lr = 1e-5  # Reduced learning rate for stability
            self.seed = 13
            self.p_cross = 0.5
            self.use_seqemb = False  # Set to True if you have ESM embeddings
            self.d_model = 512
            self.nhead = 8
            self.ff = 1024
            self.nlayers = 6
            self.z_global = 64
            self.z_local = 32
            self.state_vocab = 3
            self.decoder_hidden = 256
            self.pair_stride = 8
            self.w_pair = 0.1
            self.kl_warmup_epochs = 20
            self.klw_global = 1.0
            self.klw_local = 0.1
            self.w_dihedral = 0.05
            self.w_rama = 0.01
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.save = "checkpoints/hier_cvae.pt"
    
    args = Args()
    set_seed(args.seed)
    
    # Create data loaders
    try:
        tr_dl, va_dl, seqemb_dim = create_data_loaders(
            args.manifest_train, args.manifest_val, 
            batch_size=args.batch_size, p_cross=args.p_cross, 
            use_seqemb=args.use_seqemb, seed=args.seed
        )
    except FileNotFoundError as e:
        print(f"Data files not found: {e}")
        print("Please ensure you have the correct manifest files and data structure.")
        return None, {}
    
    # Model
    model = HierCVAE(seqemb_dim, state_vocab=args.state_vocab,
                     d_model=args.d_model, nhead=args.nhead, ff=args.ff, nlayers=args.nlayers,
                     z_g=args.z_global, z_l=args.z_local, equivariant=True,
                     decoder_hidden=args.decoder_hidden, use_dihedrals=True).to(args.device)
    
    # Train the model
    model, loss_history = train_model(model, tr_dl, va_dl, args)
    
    # Save checkpoint
    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    save_checkpoint(model, args.save, loss_history=loss_history)
    
    return model, loss_history


if __name__ == "__main__":
    print("🧬 Protein Ensemble VAE - Starting Pipeline...")
    print("=" * 60)
    
    # 1. Training 
    print("\n🏋️ PHASE 1: Training VAE Model")
    print("-" * 30)
    model, loss_dict = train_vae()
    
    if model is None:
        print("❌ Training failed. Please check your data files and try again.")
        exit(1)
    
    # 2. Plot Training Metrics
    print("\n📊 PHASE 2: Plotting Training Metrics")
    print("-" * 30)
    plot_training_metrics(loss_dict)
    
    # 3. Create PDB Files for PyMOL
    print("\n🧬 PHASE 3: Creating PDB Files for PyMOL")
    print("-" * 30)
    create_pymol_files(num_samples=5, output_dir="pymol_structures")
    
    # 4. Analyze Model Performance  
    print("\n🔬 PHASE 4: Analyzing Model Performance")
    print("-" * 30)
    analyze_model_predictions(num_samples=3, output_dir="model_analysis")
    
    # 5. Generate Conformer Ensemble
    print("\n🎲 PHASE 5: Generating Conformer Ensemble")
    print("-" * 30) 
    generate_conformer_ensemble(num_generations=5, output_dir="generated_ensemble")
    
    # 6. Test Individual Conformer Visualization
    print("\n🧬 PHASE 6: Creating Individual Conformer Visualizations")
    print("-" * 30)
    
    # Load a sample for demonstration
    dataset = ProteinEnsembleDataset("data")
    if len(dataset) > 0:
        sample = dataset[0]
        coords = sample['coords'].numpy()
        mask = sample['mask'].numpy()
        protein_id = sample['id']
        
        # Extract sequence
        sequence = extract_sequence_from_dataset(protein_id, "data")
        
        # Create individual visualizations
        plot_3d_conformer_matplotlib(
            coords, 
            title=f"{protein_id} - Original Conformer",
            save_path=f"sample_{protein_id}_3d.png",
            mask=mask,
            color_scheme="rainbow"
        )
        
        create_pymol_html(
            coords,
            title=f"{protein_id} - Interactive View",
            save_path=f"sample_{protein_id}_interactive.html",
            mask=mask,
            style="cartoon"
        )
        
        # Create PDB file
        create_pdb_file(
            coords,
            save_path=f"sample_{protein_id}.pdb",
            mask=mask,
            protein_name=f"{protein_id}_SAMPLE",
            sequence=sequence
        )
    
    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETE!")
    print("📁 Check the following directories for results:")
    print("   📊 training_plots.png - Training loss curves")
    print("   📂 pymol_structures/ - PDB files for PyMOL visualization")
    print("   📂 model_analysis/ - Model performance analysis (includes PDB files)")
    print("   📂 generated_ensemble/ - Generated conformer ensemble (includes PDB files)")
    print("   🧬 sample_*_3d.png - Individual conformer 3D plots")
    print("   🌐 sample_*_interactive.html - Interactive conformer views")
    print("   🧬 sample_*.pdb - Sample PDB file for PyMOL")
    print("\n🔬 PyMOL Usage:")
    print("   • Open PyMOL")
    print("   • File > Open > Select PDB files")
    print("   • Use 'align protein1, protein2' to superimpose structures")
    print("   • Try different representations: cartoon, sticks, spheres")
    print("=" * 60)