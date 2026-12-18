import datetime
import pandas as pd
import streamlit as st

from src.predict import load_model, PREDICTION_THRESHOLD


# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="SupplyChainIQ",
    page_icon="📦",
    layout="wide"
)


# -------------------------------
# LOAD MODEL
# -------------------------------

@st.cache_resource
def get_model():
    return load_model()


st.title("📦 SupplyChainIQ")
st.subheader("Supply Chain Late Delivery Risk Prediction")

st.write(
    "Predict the likelihood of late delivery "
    "using our trained Machine Learning model."
)

st.divider()

try:
    model = get_model()

    preprocessor = model.named_steps["preprocessing"]

    categorical_columns = next(
        columns
        for name, _, columns in preprocessor.transformers_
        if name == "categorical"
    )

    encoder = preprocessor.named_transformers_["categorical"]

    category_options = {
        column: [str(value) for value in categories]
        for column, categories
        in zip(categorical_columns, encoder.categories_)
    }

    expected_features = list(model.feature_names_in_)

    st.success("Random Forest model loaded successfully!")

except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# -------------------------------
# MODEL INFORMATION
# -------------------------------

col1, col2 = st.columns(2)

col1.metric("Model Features", len(expected_features))
col2.metric(
    "Prediction Threshold",
    f"{PREDICTION_THRESHOLD * 100:.0f}%"
)

st.divider()


# -------------------------------
# ORDER INPUT FORM
# -------------------------------

st.header("🚚 Enter Order Details")

with st.form("delivery_prediction_form"):

    st.subheader("Order Information")

    order_date = st.date_input(
        "Order Date",
        value=datetime.date(2017, 6, 15),
        min_value=datetime.date(2015, 1, 1),
        max_value=datetime.date(2018, 1, 31)
    )

    st.subheader("Customer and Product Information")

    preferred_values = {
        "Type": "DEBIT",
        "Category Name": "Cleats",
        "Customer Country": "EE. UU.",
        "Customer Segment": "Consumer",
        "Department Name": "Fan Shop",
        "Market": "LATAM",
        "Order Country": "Estados Unidos",
        "Product Name": "Smart watch",
        "Shipping Mode": "Standard Class"
    }

    selected_categories = {}

    category_cols = st.columns(2)

    for index, column in enumerate(categorical_columns):

        options = category_options[column]

        preferred = preferred_values.get(column)

        default_index = (
            options.index(preferred)
            if preferred in options
            else 0
        )

        with category_cols[index % 2]:

            selected_categories[column] = st.selectbox(
                column,
                options,
                index=default_index
            )

    st.subheader("Numerical Information")

    col1, col2 = st.columns(2)

    with col1:
        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=33.14
        )

        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=-76.85
        )

    with col2:
        discount = st.number_input(
            "Order Item Discount",
            min_value=0.0,
            max_value=500.0,
            value=14.30
        )

        discount_rate = st.number_input(
            "Order Item Discount Rate",
            min_value=0.0,
            max_value=0.25,
            value=0.09
        )

    col1, col2 = st.columns(2)

    with col1:
        product_price = st.number_input(
            "Order Item Product Price",
            min_value=0.01,
            value=59.99
        )

    with col2:
        quantity = st.number_input(
            "Order Item Quantity",
            min_value=1,
            max_value=5,
            value=1,
            step=1
        )

    sales = product_price * quantity

    st.info(f"Calculated Sales: {sales:.2f}")

    submit = st.form_submit_button(
        "🔍 Predict Delivery Risk",
        use_container_width=True
    )


# -------------------------------
# MAKE PREDICTION
# -------------------------------

if submit:

    order_values = selected_categories.copy()

    order_values.update({
        "Latitude": latitude,
        "Longitude": longitude,
        "Order Item Discount": discount,
        "Order Item Discount Rate": discount_rate,
        "Order Item Product Price": product_price,
        "Order Item Quantity": quantity,
        "Sales": sales,

        "order_year": order_date.year,
        "order_month": order_date.month,
        "order_day": order_date.day,
        "order_dayofweek": order_date.weekday(),
        "order_quarter": (order_date.month - 1) // 3 + 1
    })

    try:

        input_data = pd.DataFrame(
            [[order_values[column] for column in expected_features]],
            columns=expected_features
        )

        probability = model.predict_proba(input_data)[0, 1]

        prediction = int(
            probability >= PREDICTION_THRESHOLD
        )

        probability_percentage = probability * 100

        st.divider()
        st.header("📊 Prediction Results")

        result1, result2 = st.columns(2)

        result1.metric(
            "Late Delivery Probability",
            f"{probability_percentage:.2f}%"
        )

        result2.metric(
            "Prediction",
            "Late Delivery Risk" if prediction == 1
            else "Low Delivery Risk"
        )

        if prediction == 1:
            st.error(
                "⚠️ This order has been classified "
                "as having late delivery risk."
            )
        else:
            st.success(
                "✅ This order has been classified "
                "as having low delivery risk."
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


st.divider()

st.caption(
    "SupplyChainIQ | Academic Machine Learning Project | "
    "Predictions are estimates, not delivery guarantees."
)