# Data Directory

## Dataset Information

This project uses hotel booking data for predicting cancellations. Due to file size constraints, the full dataset is not included in this repository.

### Data Source Options

1. **Kaggle Hotel Booking Demand Dataset**
   - URL: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
   - Download the CSV file and place it in this directory as `hotel_bookings.csv`

2. **Alternative: Use Sample Data**
   - A small sample dataset can be generated for testing purposes
   - See `notebooks/hotel_cancellation_analysis.ipynb` for data generation code

### Expected Data Format

The dataset should contain the following columns:

#### Booking Information
- `hotel`: Hotel type (Resort Hotel or City Hotel)
- `is_canceled`: Target variable (0 = not canceled, 1 = canceled)
- `lead_time`: Number of days between booking and arrival
- `arrival_date_year`: Year of arrival
- `arrival_date_month`: Month of arrival
- `arrival_date_week_number`: Week number of arrival
- `arrival_date_day_of_month`: Day of arrival

#### Guest Information
- `adults`: Number of adults
- `children`: Number of children
- `babies`: Number of babies
- `country`: Country of origin

#### Booking Details
- `market_segment`: Market segment designation
- `distribution_channel`: Booking distribution channel
- `is_repeated_guest`: Whether the guest is a repeated guest
- `previous_cancellations`: Number of previous cancellations
- `previous_bookings_not_canceled`: Number of previous bookings not canceled
- `reserved_room_type`: Reserved room type
- `assigned_room_type`: Assigned room type
- `booking_changes`: Number of changes made to the booking
- `deposit_type`: Type of deposit made
- `agent`: ID of travel agent
- `company`: ID of company
- `days_in_waiting_list`: Number of days on waiting list
- `customer_type`: Type of customer
- `adr`: Average Daily Rate
- `required_car_parking_spaces`: Number of parking spaces required
- `total_of_special_requests`: Number of special requests
- `reservation_status`: Current reservation status
- `reservation_status_date`: Date of reservation status

### Data Privacy Note

This project uses publicly available or synthetic data for educational and portfolio purposes. No sensitive personal information is included.

### Instructions

1. Download the dataset from one of the sources above
2. Place the CSV file in this directory
3. Update the file path in the Jupyter notebook if using a different filename
4. Ensure the file is named `hotel_bookings.csv` or update the code accordingly

The `.gitignore` file is configured to exclude CSV files to prevent accidentally committing large datasets.
