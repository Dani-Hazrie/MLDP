import joblib
import streamlit as st
import numpy as np
import pandas as pd

# Load trained model
model = joblib.load("airline_best_rs_rf_model.pkl")

# Streamlit app
st.title("Airline Passenger Satisfaction Prediction")

st.markdown("""
This app predicts whether an airline passenger will be satisfied or dissatisfied based on their flight experience.
""")

# Create sidebar for input features
st.sidebar.header("Passenger Information")

# Customer Type
customer_type = st.sidebar.selectbox(
    "Customer Type",
    ["Loyal Customer", "disloyal Customer"]
)

# Type of Travel
type_of_travel = st.sidebar.selectbox(
    "Type of Travel",
    ["Business travel", "Personal Travel"]
)

# Class
flight_class = st.sidebar.selectbox(
    "Class",
    ["Business", "Eco Plus", "Eco"]
)

# Gender
gender = st.sidebar.selectbox(
    "Gender",
    ["Male", "Female"]
)

# Age
age = st.sidebar.slider(
    "Age",
    min_value=18,
    max_value=80,
    value=35
)

# Flight Distance
flight_distance = st.sidebar.slider(
    "Flight Distance (miles)",
    min_value=30,
    max_value=4000,
    value=500
)

# Departure Delay
departure_delay = st.sidebar.slider(
    "Departure Delay (minutes)",
    min_value=0,
    max_value=180,
    value=0
)

st.sidebar.header("Service Ratings (0-5)")

# Service Ratings
seat_comfort = st.sidebar.slider("Seat Comfort", 0, 5, 3)
inflight_wifi = st.sidebar.slider("Inflight WiFi Service", 0, 5, 3)
inflight_entertainment = st.sidebar.slider("Inflight Entertainment", 0, 5, 3)
onboard_service = st.sidebar.slider("On-board Service", 0, 5, 3)
leg_room = st.sidebar.slider("Leg Room Service", 0, 5, 3)
checkin_service = st.sidebar.slider("Checkin Service", 0, 5, 3)
cleanliness = st.sidebar.slider("Cleanliness", 0, 5, 3)
inflight_service = st.sidebar.slider("Inflight Service", 0, 5, 3)
food_drink = st.sidebar.slider("Food and Drink", 0, 5, 3)

# Ease of Online Booking
ease_online_booking = st.sidebar.slider("Ease of Online Booking", 0, 5, 3)

# Gate Location
gate_location = st.sidebar.slider("Gate Location", 0, 5, 3)

# Online Boarding
online_boarding = st.sidebar.slider("Online Boarding", 0, 5, 3)

# Baggage Handling
baggage_handling = st.sidebar.slider("Baggage Handling", 0, 5, 3)

# Predict button
if st.button("Predict Passenger Satisfaction"):
    
    # Create input dictionary
    input_data = {
        'Age': [age],
        'Flight Distance': [flight_distance],
        'Seat comfort': [seat_comfort],
        'Inflight wifi service': [inflight_wifi],
        'Inflight entertainment': [inflight_entertainment],
        'On-board service': [onboard_service],
        'Leg room service': [leg_room],
        'Checkin service': [checkin_service],
        'Cleanliness': [cleanliness],
        'Inflight service': [inflight_service],
        'Food and drink': [food_drink],
        'Gate location': [gate_location],
        'Ease of Online booking': [ease_online_booking],
        'Online boarding': [online_boarding],
        'Baggage handling': [baggage_handling],
        'Departure Delay in Minutes': [departure_delay],
        'Gender': [gender],
        'Customer Type': [customer_type],
        'Type of Travel': [type_of_travel],
        'Class': [flight_class]
    }
    
    # Convert to DataFrame
    df_input = pd.DataFrame(input_data)
    
    # Calculate Service Quality (based on your engineered feature)
    service_quality = (seat_comfort + inflight_wifi + inflight_entertainment + 
                      onboard_service + leg_room + checkin_service + 
                      cleanliness + inflight_service + food_drink) / 9
    df_input['Service_Quality'] = [service_quality]
    
    # One-hot encoding
    df_input = pd.get_dummies(df_input, drop_first=True)
    
    # Reindex to match model's feature names
    df_input = df_input.reindex(columns=model.feature_names_in_, fill_value=0)
    
    # Predict
    prediction = model.predict(df_input)[0]
    prediction_proba = model.predict_proba(df_input)[0]
    
    # Display results
    st.subheader("Prediction Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction == "satisfied":
            st.success(f"**Prediction: Satisfied** ✅")
        else:
            st.error(f"**Prediction: Dissatisfied** ❌")
    
    with col2:
        st.metric("Confidence", f"{max(prediction_proba)*100:.1f}%")
    
    # Display probabilities
    st.subheader("Prediction Probabilities")
    
    # Create a DataFrame for probabilities
    proba_df = pd.DataFrame({
        'Class': model.classes_,
        'Probability': prediction_proba
    })
    
    # Create a bar chart for probabilities
    st.bar_chart(proba_df.set_index('Class'))
    
    # Display input summary
    st.subheader("Input Summary")
    
    summary_col1, summary_col2 = st.columns(2)
    
    with summary_col1:
        st.write(f"**Demographics**")
        st.write(f"- Age: {age}")
        st.write(f"- Gender: {gender}")
        st.write(f"- Customer Type: {customer_type}")
        st.write(f"- Travel Type: {type_of_travel}")
        st.write(f"- Class: {flight_class}")
    
    with summary_col2:
        st.write(f"**Flight Details**")
        st.write(f"- Flight Distance: {flight_distance} miles")
        st.write(f"- Departure Delay: {departure_delay} min")
        st.write(f"- Service Quality Score: {service_quality:.2f}/5")

# Add some explanations
st.markdown("---")
st.markdown("""
### About This Model
This prediction model uses a Random Forest classifier trained on airline passenger satisfaction data. 
The model considers various factors including:
- Demographic information (age, gender, customer type)
- Travel details (flight distance, class, travel type)
- Service ratings across multiple categories
- Flight delays

**Note**: The model has been hyperparameter-tuned for optimal performance.
""")

# Optional: Add feature importance visualization
if st.checkbox("Show Feature Importance"):
    st.subheader("Top 10 Most Important Features")
    
    # Create feature importance DataFrame
    feat_importance = pd.DataFrame({
        'Feature': model.feature_names_in_,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(10)
    
    # Display as bar chart
    st.bar_chart(feat_importance.set_index('Feature'))
    
    # Display as table
    st.dataframe(feat_importance)

# Page styling
st.markdown(
    """
    <style>

    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        padding: 10px 24px;
        border-radius: 5px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
    """,
    unsafe_allow_html=True
)
