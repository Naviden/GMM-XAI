# Required libraries
library(readr)
library(mclust)
library(dplyr)

# Function to generate synthetic data based on GMMs
generate_synthetic_data <- function(input_file, output_file, num_samples_per_class) {
  
  # Step 1: Read the CSV file
  data <- read_csv(input_file)
  
  # Step 2: Ensure the target column exists and is the last column
  target_col <- colnames(data)[ncol(data)]
  if (target_col != "target") {
    stop("The last column must be 'target'.")
  }
  
  # Step 3: Split the data by target label
  unique_labels <- unique(data$target)
  synthetic_data <- data.frame()
  
  for (label in unique_labels) {
    # Subset data by each class label
    subset_data <- subset(data, target == label, select = -target)
    
    # Step 4: Fit a GMM model to the subset data
    gmm_model <- Mclust(subset_data)
    
    # Step 5: Generate synthetic data points using the fitted GMM
    generated_data <- data.frame()
    
    for (k in 1:gmm_model$G) {
      # For each mixture component, sample points based on the component's mean and covariance
      num_points <- round(num_samples_per_class * gmm_model$parameters$pro[k])
      if (num_points > 0) {
        # Generate multivariate normal data for this component
        sampled_points <- MASS::mvrnorm(n = num_points, 
                                        mu = gmm_model$parameters$mean[, k], 
                                        Sigma = gmm_model$parameters$variance$sigma[, , k])
        generated_data <- rbind(generated_data, sampled_points)
      }
    }
    
    # Add the target label back to the synthetic data
    generated_data <- as.data.frame(generated_data)
    generated_data$target <- label
    
    # Combine synthetic data for this label
    synthetic_data <- rbind(synthetic_data, generated_data)
  }
  
  # Step 6: Write the synthetic dataset to a new CSV file
  colnames(synthetic_data) <- c(colnames(subset_data), "target")
  write_csv(synthetic_data, output_file)
  
  return(paste("Synthetic data saved to", output_file))
}
# # Example usage:
# generate_synthetic_data("./input_data.csv", "./synthetic_data.csv", 100)