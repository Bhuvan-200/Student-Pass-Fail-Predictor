import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Set page configuration
st.set_page_config(
    page_title="Student Pass/Fail Predictor",
    page_icon="🎓",
    layout="wide"
)

# Title and description
st.title("🎓 Student Pass/Fail Predictor")
st.markdown("This application uses logistic regression to predict whether a student will pass or fail based on their study hours.")

# Generate synthetic dataset
@st.cache_data
def generate_student_data():
    """Generate synthetic student data for training the model"""
    np.random.seed(42)  # For reproducibility
    n_students = 200
    
    # Generate study hours (0 to 10 hours per day)
    study_hours = np.random.normal(5, 2, n_students)
    study_hours = np.clip(study_hours, 0, 12)  # Clip to reasonable range
    
    # Generate pass/fail outcomes based on study hours with some noise
    # Higher study hours should generally lead to higher pass probability
    pass_probability = 1 / (1 + np.exp(-(study_hours - 4)))  # Sigmoid function
    pass_fail = np.random.binomial(1, pass_probability, n_students)
    
    df = pd.DataFrame({
        'study_hours': study_hours,
        'pass': pass_fail
    })
    
    return df

# Load and prepare data
@st.cache_data
def prepare_model():
    """Prepare and train the logistic regression model"""
    df = generate_student_data()
    
    X = df[['study_hours']]
    y = df['pass']
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train logistic regression model
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions on test set
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, df, X_test, y_test, y_pred, y_pred_proba, accuracy

# Initialize model and data
model, df, X_test, y_test, y_pred, y_pred_proba, accuracy = prepare_model()

# Create two columns for layout
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📊 Data Visualization")
    
    # Create scatter plot using Streamlit's native charts
    # Prepare data for visualization
    df_viz = df.copy()
    df_viz['status'] = df_viz['pass'].apply(lambda x: 'Fail' if x == 0 else 'Pass')
    
    # Display scatter plot
    st.subheader("Study Hours vs Pass/Fail Outcomes")
    st.scatter_chart(
        data=df_viz,
        x='study_hours',
        y='pass',
        color='status',
        size=20
    )
    
    # Create logistic regression curve data
    x_curve = np.linspace(0, 12, 100)
    X_curve = x_curve.reshape(-1, 1)
    y_curve = model.predict_proba(X_curve)[:, 1]
    
    # Display regression curve
    st.subheader("Logistic Regression Curve")
    curve_df = pd.DataFrame({
        'Study Hours': x_curve,
        'Pass Probability': y_curve
    })
    st.line_chart(curve_df.set_index('Study Hours'))
    
    # Display model performance metrics
    st.subheader("📈 Model Performance")
    
    col1_1, col1_2 = st.columns(2)
    
    with col1_1:
        st.metric("Accuracy", f"{accuracy:.3f}")
        
    with col1_2:
        st.metric("Total Students", len(df))
    
    # Confusion Matrix using text display
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    
    # Create DataFrame for better display
    cm_df = pd.DataFrame(cm)
    cm_df.index = ['Actual Fail', 'Actual Pass']
    cm_df.columns = ['Predicted Fail', 'Predicted Pass']
    
    st.dataframe(cm_df, use_container_width=True)

with col2:
    st.header("🔮 Make a Prediction")
    
    # Input form for prediction
    st.subheader("Enter Study Hours")
    study_hours_input = st.slider(
        "How many hours does the student study per day?",
        min_value=0.0,
        max_value=12.0,
        value=5.0,
        step=0.1,
        help="Select the number of hours the student studies per day"
    )
    
    # Make prediction
    input_data = np.array([[study_hours_input]])
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]
    
    # Display prediction results
    st.subheader("Prediction Results")
    
    # Create prediction display
    if prediction == 1:
        st.success("✅ **PASS**")
        confidence = prediction_proba[1] * 100
        st.write(f"**Confidence:** {confidence:.1f}%")
    else:
        st.error("❌ **FAIL**")
        confidence = prediction_proba[0] * 100
        st.write(f"**Confidence:** {confidence:.1f}%")
    
    # Display probability breakdown
    st.subheader("Probability Breakdown")
    
    # Create data for bar chart
    prob_df = pd.DataFrame({
        'Outcome': ['Fail', 'Pass'],
        'Probability': [prediction_proba[0], prediction_proba[1]]
    })
    
    # Display as bar chart using Streamlit
    st.bar_chart(prob_df.set_index('Outcome'))
    
    # Display exact percentages
    col2_1, col2_2 = st.columns(2)
    with col2_1:
        st.metric("Fail Probability", f"{prediction_proba[0]:.1%}")
    with col2_2:
        st.metric("Pass Probability", f"{prediction_proba[1]:.1%}")
    
    # Additional insights
    st.subheader("💡 Insights")
    
    if study_hours_input < 2:
        st.warning("⚠️ Very low study hours. Consider increasing study time to improve chances of passing.")
    elif study_hours_input < 4:
        st.info("ℹ️ Moderate study hours. There's room for improvement.")
    elif study_hours_input < 7:
        st.success("👍 Good study hours. You're on the right track!")
    else:
        st.success("🌟 Excellent study hours. Keep up the great work!")

# Additional information section
st.header("ℹ️ About This Model")

with st.expander("How does this work?"):
    st.write("""
    **Logistic Regression Model:**
    - This model uses logistic regression to predict the probability of a student passing based on their daily study hours
    - The model was trained on synthetic data representing 200 students
    - Study hours range from 0 to 12 hours per day
    - The relationship between study hours and pass probability follows a sigmoid (S-shaped) curve
    
    **Model Features:**
    - **Input**: Study hours per day (0-12 hours)
    - **Output**: Pass/Fail prediction with confidence probability
    - **Algorithm**: Logistic Regression
    - **Training Data**: 200 synthetic student records
    """)

with st.expander("Model Limitations"):
    st.write("""
    **Important Notes:**
    - This model uses synthetic data for demonstration purposes
    - Real-world academic performance depends on many factors beyond just study hours
    - Other factors that might influence performance include:
      - Quality of study methods
      - Prior knowledge and preparation
      - Individual learning abilities
      - Course difficulty
      - External factors (health, stress, etc.)
    - Use this tool as a general guideline, not as a definitive predictor
    """)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit, Scikit-learn, and Python 🐍")