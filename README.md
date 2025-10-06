# Enhanced-Indian-Currency-Authentication-System
Educational ML-powered tool for analyzing Indian Rupee security features using computer vision. Detects watermarks, security threads, and other authentication markers. For educational purposes only - not for actual financial transactions.
# Indian Currency Authentication System 💰

A machine learning-based educational application for analyzing Indian currency notes using computer vision and Random Forest classification.



## 🎯 Purpose

This application demonstrates:
- Computer vision techniques for image analysis
- Machine learning classification using Random Forest
- Security feature detection in currency notes
- Educational insight into currency authentication methods

## ✨ Features

### Core Functionality
- **Image Upload & Analysis**: Upload images of Indian currency notes (₹10, ₹20, ₹50, ₹100, ₹200, ₹500)
- **ML-Based Classification**: Random Forest model trained on synthetic data
- **Feature Detection**: Analyzes 10 security features including:
  - Watermark
  - Security thread
  - Micro-lettering
  - Intaglio printing
  - Color-shifting ink
  - Latent image
  - Optically Variable Ink (OVI)
  - UV features
  - Angular bleed lines
  - Identification marks

### Visualizations
- Edge detection
- Binary segmentation
- UV feature simulation
- Frequency domain analysis
- Histogram analysis
- Security feature highlighting

### Reporting
- Comprehensive PDF reports with feature analysis
- Visual documentation of detected features
- Detailed security recommendations
- API verification comparison

## 🛠️ Technology Stack

### Core Libraries
```
Python 3.7+
Streamlit
NumPy
Pandas
OpenCV (cv2)
Pillow (PIL)
scikit-learn
Matplotlib
ReportLab
```

### Machine Learning
- **Algorithm**: Random Forest Classifier
- **Features**: 10 security features
- **Training Data**: 2000 synthetic samples
- **Model Accuracy**: ~95% on test data (synthetic)

## 📋 Requirements

```txt
streamlit>=1.28.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
opencv-python>=4.8.0
Pillow>=10.0.0
matplotlib>=3.7.0
reportlab>=4.0.0
```

## 🚀 Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/currency-authentication.git
cd currency-authentication
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 💻 Usage

1. **Run the Streamlit application**
```bash
streamlit run app.py
```

2. **Open your browser** to `http://localhost:8501`

3. **Upload an image** of Indian currency

4. **View analysis results** including:
   - Authentication prediction (Genuine/Counterfeit)
   - Confidence score
   - Feature analysis scores
   - Visual breakdowns
   - Downloadable PDF report

## 📊 How It Works

### Data Generation
The system uses synthetic data generated with distinct statistical patterns:
- **Genuine notes**: High scores (0.93-0.97) with low variance
- **Counterfeit notes**: Low scores (0.15-0.35) with high variance

### Feature Extraction
Advanced computer vision techniques extract features:
- **Edge Detection**: Canny algorithm for watermark analysis
- **Sobel Filters**: Security thread and gradient detection
- **Thresholding**: Micro-lettering identification
- **Frequency Analysis**: Intaglio printing patterns
- **Color Space Analysis**: OVI and color-shift detection
- **Pattern Recognition**: UV features and identification marks

### Classification
Random Forest Classifier with 200 estimators processes extracted features to predict authenticity.

## 📁 Project Structure

```
currency-authentication/
│
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── data/                          # (Optional) Sample images
│   ├── genuine/
│   └── counterfeit/
│
└── reports/                       # Generated PDF reports
```

## 🎓 Educational Information

The application includes comprehensive educational content about:
- Security features of Indian currency
- Common counterfeit detection methods
- What to do if you encounter a counterfeit note
- Legal information (IPC sections 489A-489E)

## ⚖️ Legal & Ethical Considerations

### Legal Compliance
- Knowingly passing counterfeit currency is illegal in India (IPC 489A-489E)
- This tool should not be used to create or validate counterfeit currency
- Report suspected counterfeit notes to local police or RBI

### Ethical Usage Guidelines
- Only use images you own or have permission to use
- Do not upload images of others' currency without consent
- Use only for educational and learning purposes
- Always consult official sources for actual authentication

## 🔒 Security & Privacy

- No images are stored permanently on the server
- All processing is done in-memory
- PDF reports are generated on-the-fly and not saved server-side
- No user data is collected or transmitted

## 🤝 Contributing

This is an educational project. Contributions that enhance learning value are welcome:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

**Note**: Ensure all contributions maintain the educational focus and include appropriate disclaimers.

## 📞 Support & Resources

### Official Resources
- **RBI Website**: https://www.rbi.org.in
- **Report Counterfeit**: Local police or nearest RBI office
- **RBI Helpline**: 1800-103-1906

### Technical Support
For technical issues with this application:
- Open an issue on GitHub
- Check existing documentation
- Review code comments

## ⚠️ Limitations

### Technical Limitations
- Image quality, lighting, and angle significantly affect results
- Cannot detect all counterfeiting techniques
- Synthetic training data may not reflect real-world variations
- No access to specialized authentication equipment

### Scope Limitations
- Educational demonstration only
- Not suitable for production use
- Requires professional verification for real transactions
- Cannot replace human expertise and official tools

## 📝 License

MIT License - See LICENSE file for details

**Additional Terms**: This software is provided "as is" for educational purposes only. The authors and contributors are not liable for any consequences arising from the use of this software for currency authentication in real financial transactions.

## 👥 Authors

Created for educational purposes to demonstrate machine learning and computer vision applications in currency authentication.

## 🙏 Acknowledgments

- Reserve Bank of India for public information on currency security features
- OpenCV and scikit-learn communities
- Streamlit for the excellent web framework

---

## 🔴 IMPORTANT REMINDERS

1. **This is NOT an official authentication tool**
2. **NEVER use for actual financial transactions**
3. **Always consult professional services for real currency verification**
4. **Report suspected counterfeits to authorities**
5. **Educational purposes only - no guarantees or warranties**

---

**Last Updated**: October 2025  
**Version**: 1.0.0  
**Status**: Educational Demo

For questions or concerns, please refer to official RBI resources and local authorities.

