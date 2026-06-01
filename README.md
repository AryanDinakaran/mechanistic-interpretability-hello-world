# 🧠 Brain Surgery for AI: A Mechanistic Interpretability Hello World

Hello! I'm an **AI Future Optimist**. I believe that AI is one of the most incredible tools humanity has ever created, and I'm convinced that if we understand it deeply enough, we can ensure it remains a force for good. 

To me, AI safety isn't about fear—it's about **understanding**. That's why I took up **Mechanistic Interpretability**. I wanted to stop treating neural networks like mysterious "black boxes" and instead feel like a **brain surgeon**, cracking open the skull of a model to see exactly how the "neurons" and "synapses" (weights and attention heads) are working together to solve a problem.

This project is my "Hello World" in this field. It's a tiny, transparent window into the mind of a machine.

---

## 🔍 The Project: Cracking the Parentheses Code

In this project, we train a tiny **1-layer Transformer** to solve a simple logic puzzle: **Balanced Parentheses**.

The model receives a sequence of 10 brackets (e.g., `(()())(( ))`) and must decide:
- **1 (Balanced):** Every open bracket has a matching close bracket.
- **0 (Unbalanced):** The sequence is "broken."

### How it Works (The Inner Workings)

1.  **`train_model.py` (The Education Phase):**
    - We generate all 1,024 possible combinations of 10-length brackets.
    - We use `TransformerLens`, a specialized library for "peeking inside" transformers.
    - We train a 1-layer model until it achieves 100% accuracy. At this point, the "knowledge" of how to count brackets is stored in its weights.

2.  **`interpret_model.py` (The Surgery Phase):**
    - This is where the magic happens. We load the trained model and use a technique called **Activation Catching**.
    - **Logit Attribution:** We look at the final decision and trace it back. Did the Attention Layer find the answer, or did the MLP (the "memory" part) do the heavy lifting?
    - **Attention Patterns:** We visualize how the model's "heads" look at different parts of the string. You can actually see the model "looking back" at previous brackets to try and match them!

---

## 🚀 How to Execute This

Follow these steps to run the "brain surgery" on your own machine.

### 1. Prepare the Operating Room (Setup)
I recommend using a virtual environment to keep things clean:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Train the "Brain"
This script will train the model from scratch. It only takes about a minute on a normal computer.
```bash
python train_model.py
```
You will see the accuracy climb to 1.000 (100%). Once finished, it saves the brain to `tiny_model.pth`.

### 3. Perform the Interpretation
Now, let's see what the model actually learned:
```bash
python interpret_model.py
```
This script will analyze a few samples and generate **Attention Maps** (look for `.png` files in your folder). These maps show you exactly which brackets the model was "thinking about" when it made its choice.

---

## ✨ Final Thoughts
I'm not an expert yet, but I'm an optimist diving deep. This project is proof that we *can* understand AI. If we can reverse-engineer a tiny model that counts brackets today, we are one step closer to understanding the giants of tomorrow. 

Let's build a safe, aligned, and brilliant future together! 🚀
