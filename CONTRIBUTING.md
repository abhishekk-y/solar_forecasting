# Contribution Guidelines

Thank you for considering contributing to this Solar Power Forecasting project! Here's how you can help:

## 🐛 Reporting Bugs

Found a bug? Please open an issue with:
- Clear description of what went wrong
- Steps to reproduce the issue
- Expected vs actual behavior
- Your environment (Python version, OS, etc.)

**Example:**
```
Title: Model fails on empty dataset

Description:
When running main.py with an empty CSV file, the model crashes.

Steps:
1. Create empty Plant_1_Generation_Data.csv
2. Run python main.py
3. Error occurs

Expected: Proper error message

Actual: AttributeError on line 42
```

## 💡 Suggesting Features

Have an idea? Please:
1. Check if it's already discussed in issues
2. Describe the feature clearly
3. Explain why it would be useful
4. Provide any examples or mockups

## 📝 Pull Request Process

1. **Fork** the repository
2. **Clone** your fork: `git clone <your-fork-url>`
3. **Create** feature branch: `git checkout -b feature/YourFeature`
4. **Make** your changes
5. **Test** your code: `python main.py`
6. **Commit**: `git commit -m "Add YourFeature"`
7. **Push**: `git push origin feature/YourFeature`
8. **Open** Pull Request with clear description

## 🧪 Testing Guidelines

Before submitting PR:
- ✅ Run model training on sample data
- ✅ Verify all 6 plots are generated
- ✅ Check prediction CSV is created
- ✅ Ensure no new errors in main.py execution

## 📚 Code Style

Follow PEP 8:
- Use meaningful variable names
- Add docstrings to functions
- Keep functions focused and concise
- Comment complex logic

**Example:**
```python
def load_data(filepath):
    """
    Load CSV data from filepath.
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        DataFrame with loaded data
    """
    df = pd.read_csv(filepath)
    return df
```

## 🎯 Priority Areas for Contribution

We're actively seeking help with:
1. **Data Augmentation**: Add more historical data sources
2. **Hyperparameter Tuning**: Optimize learning rate, batch size
3. **Ensemble Methods**: Implement GRU, Transformers
4. **Documentation**: Improve docstrings and tutorials
5. **Testing**: Add unit tests and integration tests
6. **Performance**: Reduce inference time, optimize memory

## 📞 Questions?

- Open a GitHub Discussion
- Check existing issues for answers
- Review documentation in README.md

## ✨ Recognition

Contributors will be:
- ⭐ Mentioned in README.md
- 📝 Added to contributors list
- 🎉 Celebrated in release notes

---

**Thank you for making Solar Power Forecasting better!** 🚀
