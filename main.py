# This is a sample Python script.

# Press Maj+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
import pandas as pd
import subprocess
import sys
from train_model import (
    clean_data,
    analyze_missing_values,
    analyze_correlations,
    iteration_1_full_features,
    iteration_2_selected_features,
    iteration_3_pca,
    compare_iterations,
    train_and_save_final_model,
    predict_house_price
)


def main():

    print("\n" + "█" * 80)
    print("REAL ESTATE PRICE PREDICTIVE ANALYSIS - COMPLETE PROJECT".center(80))
    print("█" * 80)

    # ======================================================
    # STEP 1: DATA LOADING
    # ======================================================
    filepath = "C:\\Users\\ASUS\\Downloads\\train.csv"
    print(f"\n📂 Loading data from: {filepath}")
    data = pd.read_csv(filepath)
    print(f"✓ Data loaded: {data.shape[0]} rows × {data.shape[1]} columns")

    # ======================================================
    # STEP 2: MISSING VALUES ANALYSIS
    # ======================================================
    print("\n" + "=" * 80)
    print("STEP 1: MISSING VALUES ANALYSIS".center(80))
    print("=" * 80)
    analyze_missing_values(data)

    # ======================================================
    # STEP 3: DATA CLEANING
    # ======================================================
    print("\n" + "=" * 80)
    print("STEP 2: DATA CLEANING".center(80))
    print("=" * 80)
    data_clean = clean_data(data)

    # ======================================================
    # STEP 4: CORRELATION ANALYSIS
    # ======================================================
    print("\n" + "=" * 80)
    print("STEP 3: CORRELATION ANALYSIS".center(80))
    print("=" * 80)
    corr_target = analyze_correlations(data_clean)

    # ======================================================
    # STEP 5: ITERATION 1 - ALL VARIABLES
    # ======================================================
    print("\n" + "=" * 80)
    print("STEP 4: MODELING".center(80))
    print("=" * 80)
    results_iter1 = iteration_1_full_features(data_clean)

    # ======================================================
    # STEP 6: ITERATION 2 - FEATURE SELECTION
    # ======================================================
    results_iter2 = iteration_2_selected_features(data_clean, corr_target)

    # ======================================================
    # STEP 7: ITERATION 3 - PCA
    # ======================================================
    results_iter3 = iteration_3_pca(data_clean)

    # ======================================================
    # STEP 8: COMPARISON OF THE 3 ITERATIONS
    # ======================================================
    comparison = compare_iterations(results_iter1, results_iter2, results_iter3)

    # ======================================================
    # STEP 9: TRAINING AND SAVING FINAL MODEL
    # ======================================================
    final_model, metadata = train_and_save_final_model(data_clean, corr_target)

    # ======================================================
    # STEP 10: PREDICTION EXAMPLE
    # ======================================================
    print("\n" + "=" * 80)
    print("🎯 PREDICTION EXAMPLE".center(80))
    print("=" * 80)

    # Define characteristics of an example house
    example_house = {
        'OverallQual': 7,
        'GrLivArea': 1800,
        'TotalBsmtSF': 1200,
        'GarageArea': 500,
        'FullBath': 2,
        'YearBuilt': 2005,
        'YearRemodAdd': 2005,
        'GarageYrBlt': 2005,
        'TotRmsAbvGrd': 7,
        'BedroomAbvGr': 3,
        'KitchenAbvGr': 1,
        'ExterQual': 'Gd',
        'KitchenQual': 'Gd',
        'BsmtQual': 'TA',
        'GarageFinish': 'Fin',
        'GarageType': 'Attchd',
        'Neighborhood': 'NAmes'
    }

    # Prediction
    predicted_price = predict_house_price(final_model, metadata, example_house)

    # Display results
    print("\n📋 Example house characteristics:")
    for key, value in example_house.items():
        print(f"   • {key}: {value}")

    print(f"\n💰 Estimated price: ${predicted_price:,.2f}")
    print(
        f"📊 Confidence interval (±RMSE): ${predicted_price - metadata['rmse_test']:,.2f} - ${predicted_price + metadata['rmse_test']:,.2f}")

    # ======================================================
    # STEP 11: FINAL INSTRUCTIONS AND STREAMLIT LAUNCH
    # ======================================================
    print("\n" + "█" * 80)
    print("✅ ANALYSIS COMPLETED SUCCESSFULLY".center(80))
    print("█" * 80)

    print("\n📁 Generated files:")
    print("   ✓ model_final_random_forest.pkl")
    print("   ✓ model_metadata.pkl")

    print("\n📊 Performance summary:")
    print(f"   • Best model: Random Forest (Iteration 2)")
    print(f"   • RMSE: ${metadata['rmse_test']:,.2f}")
    print(f"   • R² Score: {metadata['r2_test']:.4f}")

    print("\n" + "█" * 80)

    # Ask if user wants to launch Streamlit application
    print("\n🚀 Do you want to launch the Streamlit web application now?")
    response = input("   Type 'yes' or 'y' to launch, or press Enter to quit: ").strip().lower()

    if response in ['oui', 'o', 'yes', 'y']:
        print("\n🌐 Launching Streamlit application...")
        print("   The application will open in your browser")
        print("   To stop the application, press Ctrl+C in the terminal")
        print("\n" + "=" * 80)

        try:
            # Launch Streamlit
            subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
        except KeyboardInterrupt:
            print("\n\n✅ Streamlit application stopped")
        except Exception as e:
            print(f"\n❌ Error launching Streamlit: {e}")
            print("💡 You can launch manually with: streamlit run app.py")
    else:
        print("\n✅ Program completed")
        print("💡 To launch the application later, use: streamlit run app.py")

    print("\n" + "█" * 80)


# ======================================================
# PROGRAM ENTRY POINT
# ======================================================
if __name__ == "__main__":
    main()