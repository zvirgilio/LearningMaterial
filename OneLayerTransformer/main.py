import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import random
import unittest

# ==========================================
# PART 1: THE TOY MODEL ARCHITECTURE
# ==========================================

class OneLayerTransformer(nn.Module):
    """
    A simplified Transformer with:
    - No LayerNorm (for mathematical purity in this exercise)
    - 1 Layer of Multi-Head Attention
    - Decoupled embedding/unembedding for clarity
    """
    def __init__(self, vocab_size=100, d_model=64, num_heads=4, d_head=16):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_head
        
        # Embeddings
        self.W_E = nn.Parameter(torch.randn(vocab_size, d_model)) # (V, d_model)
        self.W_U = nn.Parameter(torch.randn(d_model, vocab_size)) # (d_model, V)
        
        # Attention Weights (Parameter shapes following standard PyTorch convention)
        # Note: In the paper, W_V is (d_head, d_model), but PyTorch Linear layers 
        # store weights as (out_features, in_features). We will handle this in exercises.
        self.W_Q = nn.Parameter(torch.randn(num_heads, d_head, d_model))
        self.W_K = nn.Parameter(torch.randn(num_heads, d_head, d_model))
        self.W_V = nn.Parameter(torch.randn(num_heads, d_head, d_model))
        self.W_O = nn.Parameter(torch.randn(num_heads, d_model, d_head))

    def forward(self, x):
        # A minimal forward pass (not strictly needed for the eigenvalue exercise, 
        # but good for context)
        # x: (batch, seq_len) indices
        embed = F.embedding(x, self.W_E) # (B, S, d_model)
        # ... Attention mechanism would go here ...
        return embed

# ==========================================
# PART 2: STUDENT EXERCISES
# ==========================================

class InterpretationLab:
    def __init__(self, model):
        self.model = model

    def get_ov_circuit(self, head_index):
        """
        EXERCISE 1: Compute the OV (Output-Value) Circuit Matrix for a specific head.
        
        The OV circuit represents the linear transformation performed by the head 
        on the residual stream content, ignoring the attention pattern.
        
        Formula: W_OV = W_O * W_V
        
        Args:
            head_index (int): The index of the head to analyze.
            
        Returns:
            torch.Tensor: Matrix of shape (d_model, d_model)
        """
        # TODO: Extract W_O and W_V for the specific head.
        # Be careful with matrix multiplication order and shapes!
        # W_V shape in model: (d_head, d_model) -> Acts on input x (d_model)
        # W_O shape in model: (d_model, d_head) -> Acts on V output
        
        # Your Code Here:
        W_V_head = self.model.W_V[head_index] # Shape: (d_head, d_model)
        W_O_head = self.model.W_O[head_index] # Shape: (d_model, d_head)
        
        # Hint: We want a matrix M such that y = M x.
        # First x goes through V, then O.
        W_OV = torch.matmul(W_O_head, W_V_head)
        
        return W_OV

    def get_full_circuit(self, head_index):
        """
        EXERCISE 2: Compute the Full Copying Circuit (Vocab -> Vocab).
        
        To understand if a head copies tokens, we look at the path:
        Token -> Embedding -> OV Circuit -> Unembedding -> Logits
        
        Formula: M_full = W_U * W_OV * W_E
        
        Note: In real models (vocab=50k), this matrix is too big (50k x 50k).
        But in our toy model (vocab=100), this is computationally cheap.
        
        Args:
            head_index (int): The index of the head.
            
        Returns:
            torch.Tensor: Matrix of shape (vocab_size, vocab_size)
        """
        # TODO: Get the OV circuit using the function above.
        # Then multiply by W_U (left) and W_E (right).
        
        # Recall shapes:
        # W_U: (d_model, vocab_size) -- wait, normally (d_model, V) implies x is (V). 
        # But usually in math we do W_U * x where x is (d_model).
        # Our W_U definition: (d_model, vocab_size). 
        # Actually, let's check the init: self.W_U is (d_model, vocab_size).
        # We need to output Logits (vocab_size).
        # W_E is (vocab_size, d_model).
        
        # Let's standardize on row-vectors vs column-vectors.
        # The paper uses column vectors x.
        # W_E_T would project one-hot to d_model.
        # Let's assume standard PyTorch weights.
        
        # Your Code Here:
        W_OV = self.get_ov_circuit(head_index) # (d_model, d_model)
        
        # The path is: OneHot (V) -> W_E (V, d) -> W_OV (d, d) -> W_U^T (d, V) -> Logits
        # Wait, check W_U shape in __init__: (d_model, vocab_size).
        # To go d_model -> vocab, we usually transpose standard Linear weights.
        # But here W_U is explicitly (d_model, vocab_size). 
        # So we want (Vocab, d_model) * (d_model, d_model) * (d_model, Vocab) 
        # resulting in (Vocab, Vocab).
        
        # Let's calculate the term that maps input token j to output token i.
        # W_E: (V, d)
        # W_OV: (d, d)
        # W_U: (d, V)
        
        # M = W_E @ W_OV @ W_U  <-- This would result in (V, V)
        # Let's check: Input (1, V) @ (V, V) -> Output (1, V).
        
        W_E = self.model.W_E
        W_U = self.model.W_U
        
        M_full = torch.matmul(torch.matmul(W_E, W_OV), W_U)
        
        return M_full

    def get_eigenvalues(self, head_index):
        """
        EXERCISE 3: Compute Eigenvalues of the Full Circuit.
        
        We want to analyze the spectrum of the full circuit matrix.
        
        Args:
            head_index (int).
            
        Returns:
            torch.Tensor: Complex eigenvalues of the full circuit matrix.
        """
        # TODO: Get full circuit, compute eigenvalues.
        # Use torch.linalg.eig
        
        # Your Code Here:
        M_full = self.get_full_circuit(head_index)
        eigenvalues, _ = torch.linalg.eig(M_full)
        return eigenvalues


# ==========================================
# PART 3: HELPERS & VISUALIZATION
# ==========================================

def inject_copying_head(model, head_index=0):
    """
    Helps verification. Manually sets the weights of a specific head
    to perform near-perfect copying.
    
    If the code is correct, this head should show eigenvalues at 0 degrees.
    """
    with torch.no_grad():
        # 1. Make W_OV the Identity matrix (passing info through unchanged)
        # We set W_V to Identity and W_O to Identity (scaled)
        d_model = model.d_model
        d_head = model.d_head
        
        # Reset to small random noise
        model.W_V.data[head_index] = torch.randn(d_head, d_model) * 0.01
        model.W_O.data[head_index] = torch.randn(d_model, d_head) * 0.01
        
        # Force Identity-like behavior on the first d_head dimensions
        for i in range(d_head):
            model.W_V.data[head_index][i, i] = 1.0
            model.W_O.data[head_index][i, i] = 1.0
            
        # 2. Make W_E and W_U align so that W_U * W_E approx Identity
        # (This is a simplification, but sufficient for the eigenvalues to appear positive)
        model.W_U.data = model.W_E.data.T + (torch.randn_like(model.W_U.data) * 0.01)

def plot_eigenvalues(eigenvalues_list, title="Eigenvalue Spectrum"):
    """
    Recreates the polar plot style from the paper.
    """
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111, projection='polar')
    
    colors = ['b', 'g', 'r', 'c']
    
    for i, evals in enumerate(eigenvalues_list):
        # Convert to numpy
        evals = evals.detach().numpy()
        
        # Calculate radius (log magnitude) and angle
        # We add a small epsilon to avoid log(0)
        r = np.log10(np.abs(evals) + 1e-9)
        theta = np.angle(evals)
        
        ax.scatter(theta, r, label=f'Head {i}', alpha=0.6, s=20, c=colors[i % len(colors)])

    ax.set_title(title)
    ax.set_rmin(-5) # Adjust based on your log scale
    ax.grid(True)
    plt.legend(loc='lower left')
    plt.show()

# ==========================================
# PART 4: UNIT TESTS
# ==========================================

class TestTransformerCircuits(unittest.TestCase):
    def setUp(self):
        self.model = OneLayerTransformer(vocab_size=100, d_model=32, num_heads=2, d_head=32)
        self.lab = InterpretationLab(self.model)
        
    def test_ov_shape(self):
        ov = self.lab.get_ov_circuit(0)
        self.assertEqual(ov.shape, (32, 32), "OV circuit should be (d_model, d_model)")
        
    def test_full_circuit_shape(self):
        full = self.lab.get_full_circuit(0)
        self.assertEqual(full.shape, (100, 100), "Full circuit should be (vocab, vocab)")
        
    def test_copying_eigenvalues(self):
        # Inject copying behavior into Head 0
        inject_copying_head(self.model, head_index=0)
        
        evals = self.lab.get_eigenvalues(0)
        
        # In a copying head, dominant eigenvalues are positive real.
        # Their angle should be close to 0.
        
        # Sort by magnitude
        sorted_indices = torch.argsort(torch.abs(evals), descending=True)
        top_eval = evals[sorted_indices[0]]
        
        angle = torch.angle(top_eval).item()
        
        print(f"\nTop Eigenvalue for Copying Head: {top_eval:.4f}")
        print(f"Angle: {angle:.4f} radians")
        
        # Allow small margin of error for random noise
        self.assertTrue(abs(angle) < 0.2, "Dominant eigenvalue of copying head should be Real Positive (Angle ~ 0)")

# ==========================================
# PART 5: TRAINING AND DATA
# ==========================================

def generate_skip_trigram_data(batch_size=32, seq_len=20, vocab_size=100):
    """
    Generates sequences with embedded dependencies.
    Rule: If 'trigger_A' appears, and later 'trigger_B' appears, 
          the next token IS 'target'.
    """
    # Define a rule: (A, B) -> C
    # Example: If we see 10... then 20... -> predict 30
    rules = [
        (10, 20, 30),
        (40, 50, 60),
        (70, 80, 90)
    ]
    
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    y = torch.randint(0, vocab_size, (batch_size, seq_len)) # Targets
    
    # Iterate through batch and inject rules
    for b in range(batch_size):
        # Default target is just the next token (shifted)
        y[b, :-1] = x[b, 1:]
        
        # Inject sparse dependencies
        for (A, B, C) in rules:
            # Randomly place A and B in the sequence
            # Ensure A comes before B
            idx_A = random.randint(0, seq_len - 5)
            idx_B = random.randint(idx_A + 2, seq_len - 2)
            
            x[b, idx_A] = A
            x[b, idx_B] = B
            
            # The token AFTER B must be C
            y[b, idx_B] = C 
            # Note: We don't overwrite x[b, idx_B+1] because 
            # autoregressive training predicts y based on x up to B.

    return x, y

def get_shakespeare_data(block_size=32):
    # Download Tiny Shakespeare
    #TODO: move tiny shakespeare to directory as input.txt and read from file


    # Create simple character-level tokenizer
    chars = sorted(list(set(text)))
    vocab_size = len(chars) # Should be ~65
    stoi = { ch:i for i,ch in enumerate(chars) }
    itos = { i:ch for i,ch in enumerate(chars) }
    
    # Encode entire dataset
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    
    # Split training/validation
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    def get_batch(batch_size):
        ix = torch.randint(len(train_data) - block_size, (batch_size,))
        x = torch.stack([train_data[i:i+block_size] for i in ix])
        y = torch.stack([train_data[i+1:i+block_size+1] for i in ix])
        return x, y, vocab_size
        
    return get_batch

def train_model(model, data_generator, steps=1000):
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    
    print(f"Training for {steps} steps...")
    
    for i in range(steps):
        # 1. Get Batch
        # If using synthetic:
        x, y = data_generator(batch_size=32, seq_len=32, vocab_size=model.vocab_size)
        
        # 2. Forward Pass
        # Note: Your OneLayerTransformer returns embeddings. 
        # In a real loop, you need to finish the forward pass to get logits.
        # Assuming you implemented the Attention + Logits in your class:
        logits = model(x) # Shape: (B, T, Vocab)
        
        # 3. Loss
        # PyTorch CrossEntropy expects (B, C, T) or (N, C)
        B, T, V = logits.shape
        loss = loss_fn(logits.view(B*T, V), y.view(B*T))
        
        # 4. Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"Step {i}, Loss: {loss.item():.4f}")

    print("Training Complete.")

# ==========================================
# PART 6: MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # 1. Run Tests
    print("Running Tests...")
    unittest.main(argv=[''], verbosity=1, exit=False)
    
    print("\ngenerating Visualization...")
    
    # 2. Setup Model
    vocab = 100
    model = OneLayerTransformer(vocab_size=vocab, d_model=64, num_heads=4, d_head=16)
    lab = InterpretationLab(model)
    
    # 3. Inject "Copying" into Head 0, leave Head 1, 2, 3 random
    inject_copying_head(model, head_index=0)
    
    # 4. Collect Eigenvalues
    all_eigenvalues = []
    for h in range(4):
        evals = lab.get_eigenvalues(h)
        all_eigenvalues.append(evals)
    
    # 5. Plot
    # You should see Head 0 clustered on the right (0 degrees),
    # while others are scattered randomly around the center.
    plot_eigenvalues(all_eigenvalues, title="Recreation of Copying Detection (Head 0 is Copying)")
    
    print("Done. Check the plot for the 'Copying' signature at angle 0.")