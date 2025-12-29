import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# ======================================================
# PAGE CONFIGURATION
# ======================================================
st.set_page_config(
    page_title="Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        margin: 2rem 0;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        font-size: 1.2rem;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 10px;
        border: none;
        margin-top: 1rem;
    }
    .stButton>button:hover {
        background-color: #145a8c;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)


# ======================================================
# MODEL LOADING
# ======================================================
@st.cache_resource
def load_model():
    """Load the model and metadata"""
    try:
        model = joblib.load("model_final_random_forest.pkl")
        metadata = joblib.load("model_metadata.pkl")
        return model, metadata, None
    except Exception as e:
        return None, None, str(e)


# ======================================================
# VALIDATION FUNCTIONS
# ======================================================
def validate_business_rules(data_dict):
    """Validate business rules and return warnings"""
    warnings = []
    adjustments = {}

    # Rule 1: Maximum 2 kitchens
    if data_dict['KitchenAbvGr'] > 2:
        warnings.append("⚠️ Warning: More than 2 kitchens is unusual for a residential house")

    # Rule 2: Block years > 2010 (training dataset limit)
    if data_dict['YearBuilt'] > 2010:
        warnings.append(f"⚠️ Year built ({data_dict['YearBuilt']}) adjusted to 2010 (model limit)")
        adjustments['YearBuilt'] = 2010
        data_dict['YearBuilt'] = 2010

    if data_dict['YearRemodAdd'] > 2010:
        warnings.append(f"⚠️ Remodel year ({data_dict['YearRemodAdd']}) adjusted to 2010 (model limit)")
        adjustments['YearRemodAdd'] = 2010
        data_dict['YearRemodAdd'] = 2010

    if data_dict['GarageYrBlt'] > 2010 and data_dict['GarageYrBlt'] != 0:
        warnings.append(f"⚠️ Garage year built ({data_dict['GarageYrBlt']}) adjusted to 2010 (model limit)")
        adjustments['GarageYrBlt'] = 2010
        data_dict['GarageYrBlt'] = 2010

    # Rule 3: Remodel year cannot be before construction
    if data_dict['YearRemodAdd'] < data_dict['YearBuilt']:
        warnings.append(
            f"⚠️ Remodel year ({data_dict['YearRemodAdd']}) adjusted to year built ({data_dict['YearBuilt']})")
        adjustments['YearRemodAdd'] = data_dict['YearBuilt']
        data_dict['YearRemodAdd'] = data_dict['YearBuilt']

    # Rule 4: Garage year cannot be before house construction
    if data_dict['GarageYrBlt'] != 0 and data_dict['GarageYrBlt'] < data_dict['YearBuilt']:
        warnings.append(
            f"⚠️ Garage year ({data_dict['GarageYrBlt']}) adjusted to year built ({data_dict['YearBuilt']})")
        adjustments['GarageYrBlt'] = data_dict['YearBuilt']
        data_dict['GarageYrBlt'] = data_dict['YearBuilt']

    # Rule 5: Consistency between number of rooms and bedrooms
    if data_dict['BedroomAbvGr'] > data_dict['TotRmsAbvGrd']:
        warnings.append(
            f"⚠️ Number of bedrooms ({data_dict['BedroomAbvGr']}) cannot exceed total rooms ({data_dict['TotRmsAbvGrd']})")

    # Rule 6: Consistent living area
    if data_dict['GrLivArea'] < 500:
        warnings.append("⚠️ Very small living area (< 500 sq ft). Prediction may be inaccurate.")

    if data_dict['GrLivArea'] > 4000:
        warnings.append("⚠️ Very large living area (> 4000 sq ft). Prediction may be inaccurate.")

    # Rule 7: Garage without area
    if data_dict['GarageArea'] > 0 and data_dict['GarageType'] == 'None':
        warnings.append("⚠️ Inconsistency: Garage area defined but garage type = 'None'")

    # Rule 8: Bathroom consistent with size
    if data_dict['FullBath'] == 0 and data_dict['GrLivArea'] > 1000:
        warnings.append("⚠️ Warning: No full bathroom for a house of this size is unusual")

    return warnings, adjustments, data_dict


# ======================================================
# MAIN INTERFACE
# ======================================================
def main():
    # Header
    st.markdown('<div class="main-header">🏠 Real Estate Price Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Estimate your house price in a few clicks</div>',
                unsafe_allow_html=True)

    # Model loading
    model, metadata, error = load_model()

    if error:
        st.error(f"❌ Error loading model: {error}")
        st.info("💡 Make sure you have run main.py to train and save the model.")
        return

    st.success("✅ Model loaded successfully!")

    # Display model performance
    with st.expander("📊 Model Performance"):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("RMSE Test", f"${metadata['rmse_test']:,.2f}")
        with col2:
            st.metric("R² Score", f"{metadata['r2_test']:.4f}")

    # Important information about model limitations
    with st.expander("ℹ️ Important Information"):
        st.markdown("""
        **Model Limitations:**
        - 📅 The model was trained on data up to 2010
        - 🏠 Predictions are more accurate for typical houses
        - ⚠️ Years after 2010 will be automatically adjusted to 2010
        - 📊 Automatic validations are applied to ensure data consistency
        """)

    # Separator
    st.markdown("---")

    # Input form
    st.markdown("### 📝 House Features")

    # Column organization
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 🏗️ General Features")
        overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5,
                                 help="Overall material and finish rating")
        gr_liv_area = st.number_input("Living Area (sq ft)", 500, 5000, 1500,
                                      help="Above ground living area")
        total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 3000, 1000,
                                        help="Total basement area")
        garage_area = st.number_input("Garage Area (sq ft)", 0, 1500, 400,
                                      help="Garage size in square feet")

    with col2:
        st.markdown("#### 🛏️ Rooms and Spaces")
        full_bath = st.selectbox("Full Bathrooms", [0, 1, 2, 3, 4], index=2)
        bedroom_abvgr = st.selectbox("Bedrooms Above Ground", [0, 1, 2, 3, 4, 5], index=3)
        kitchen_abvgr = st.selectbox("Kitchens", [1, 2], index=0,
                                     help="⚠️ Maximum 2 kitchens recommended")
        totrms_abvgrd = st.slider("Total Rooms", 2, 15, 7)

    with col3:
        st.markdown("#### 📅 Year and Quality")
        year_built = st.number_input("Year Built", 1872, 2010, 2000,
                                     help="⚠️ Maximum 2010 (model limit)")
        year_remod_add = st.number_input("Remodel Year", 1950, 2010, 2000,
                                         help="⚠️ Maximum 2010 (model limit)")
        garage_yr_blt = st.number_input("Garage Year Built", 0, 2010, 2000,
                                        help="⚠️ Maximum 2010 | 0 if no garage")

    # Quality section
    st.markdown("---")
    st.markdown("### ⭐ Qualities and Finishes")

    col4, col5, col6 = st.columns(3)

    with col4:
        exter_qual = st.selectbox("Exterior Quality",
                                  ["Ex (Excellent)", "Gd (Good)", "TA (Average)", "Fa (Fair)", "Po (Poor)"],
                                  index=1)
        kitchen_qual = st.selectbox("Kitchen Quality",
                                    ["Ex (Excellent)", "Gd (Good)", "TA (Average)", "Fa (Fair)", "Po (Poor)"],
                                    index=1)

    with col5:
        bsmt_qual = st.selectbox("Basement Quality",
                                 ["None (No Basement)", "Ex (Excellent)", "Gd (Good)", "TA (Average)",
                                  "Fa (Fair)"],
                                 index=2)
        garage_finish = st.selectbox("Garage Finish",
                                     ["None (No Garage)", "Fin (Finished)", "RFn (Rough Finished)", "Unf (Unfinished)"],
                                     index=1)

    with col6:
        garage_type = st.selectbox("Garage Type",
                                   ["None", "Attchd (Attached)", "Detchd (Detached)", "BuiltIn", "Basment", "CarPort"],
                                   index=1)
        neighborhood = st.selectbox("Neighborhood",
                                    ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "Gilbert", "NridgHt",
                                     "Sawyer", "NWAmes", "SawyerW", "Mitchel", "BrkSide", "Crawfor", "IDOTRR",
                                     "Timber", "NoRidge", "StoneBr", "SWISU", "ClearCr", "MeadowV", "Blmngtn",
                                     "BrDale", "Veenker", "NPkVill", "Blueste"],
                                    index=0)

    # Prediction button
    st.markdown("---")

    if st.button("🚀 ESTIMATE PRICE", use_container_width=True):
        # Data preparation
        input_dict = {
            'OverallQual': overall_qual,
            'GrLivArea': gr_liv_area,
            'TotalBsmtSF': total_bsmt_sf,
            'GarageArea': garage_area,
            'FullBath': full_bath,
            'YearBuilt': year_built,
            'YearRemodAdd': year_remod_add,
            'GarageYrBlt': garage_yr_blt,
            'TotRmsAbvGrd': totrms_abvgrd,
            'BedroomAbvGr': bedroom_abvgr,
            'KitchenAbvGr': kitchen_abvgr,
            'ExterQual': exter_qual.split()[0],
            'KitchenQual': kitchen_qual.split()[0],
            'BsmtQual': bsmt_qual.split()[0],
            'GarageFinish': garage_finish.split()[0],
            'GarageType': garage_type.split()[0] if "None" not in garage_type else "None",
            'Neighborhood': neighborhood
        }

        # Business rules validation
        warnings, adjustments, input_dict = validate_business_rules(input_dict)

        # Display warnings
        if warnings:
            st.markdown("### ⚠️ Warnings and Adjustments")
            for warning in warnings:
                st.warning(warning)

            if adjustments:
                st.info(
                    f"**Applied adjustments:** {len(adjustments)} value(s) modified to meet model constraints")

        # Convert to DataFrame
        input_data = pd.DataFrame([input_dict])

        # Add missing columns with default values
        for col in metadata['selected_features']:
            if col not in input_data.columns and col != 'SalePrice':
                if col in metadata['numeric_features']:
                    input_data[col] = 0
                else:
                    input_data[col] = "None"

        # Reorganize columns in the correct order
        feature_order = [col for col in metadata['selected_features'] if col != 'SalePrice']
        input_data = input_data[feature_order]

        # Prediction
        try:
            prediction = model.predict(input_data)[0]

            # Display result
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            st.markdown("### 🎯 Estimated House Price")
            st.markdown(f'<div class="prediction-value">${prediction:,.2f}</div>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

            # Confidence interval
            lower_bound = prediction - metadata['rmse_test']
            upper_bound = prediction + metadata['rmse_test']
            st.info(f"📊 Confidence Interval (±RMSE): ${lower_bound:,.2f} - ${upper_bound:,.2f}")

            # Reliability indicator
            col_reliability1, col_reliability2 = st.columns(2)
            with col_reliability1:
                reliability_score = 100 - (len(warnings) * 10)
                reliability_score = max(reliability_score, 50)  # Minimum 50%
                st.metric("🎯 Prediction Reliability", f"{reliability_score}%")

            with col_reliability2:
                quality_label = "Excellent" if reliability_score >= 90 else "Good" if reliability_score >= 75 else "Average"
                st.metric("📈 Estimate Quality", quality_label)

            # Details
            with st.expander("📋 Prediction Details"):
                st.write("**Data used (after validation):**")
                display_data = input_dict.copy()
                if adjustments:
                    st.write("**⚠️ Adjusted values:**")
                    for key, value in adjustments.items():
                        st.write(f"- {key}: adjusted to {value}")
                    st.write("")
                st.dataframe(pd.DataFrame([display_data]))

        except Exception as e:
            st.error(f"❌ Prediction error: {e}")
            st.info("💡 Check that all data is correct and try again")

    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #888; padding: 2rem;'>
            <p>💡 This application uses a Random Forest model trained on real estate data (2006-2010)</p>
            <p>🎯 Model Accuracy: RMSE = ${:,.2f} | R² = {:.4f}</p>
            <p>⚠️ Predictions are indicative and do not replace professional evaluation</p>
        </div>
    """.format(metadata['rmse_test'], metadata['r2_test']), unsafe_allow_html=True)


# ======================================================
# EXECUTION
# ======================================================
if __name__ == "__main__":
    main()