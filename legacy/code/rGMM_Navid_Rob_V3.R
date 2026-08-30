# Required libraries
library(readr)
library(mclust)
library(dplyr)



# REMOVE
param1 <- "../artifacts/breast_cancer_input_data.csv"
param2 <- "../artifacts/breast_cancer_synthetic_data.csv"
param3 <- 1000


# args <- commandArgs(trailingOnly = TRUE)  # Get command-line arguments

# # Extract parameters
# param1 <- args[1]
# param2 <- args[2]
# param3 <- args[3]

# param3 <- as.numeric(args[3])  


# Function to generate synthetic data based on GMMs
generate_synthetic_data <- function(param1, param2, param3, K_max=10) {
  
  # Step 1: Read the CSV file
  data <- read_csv(param1)
  
  # Step 2: Ensure the target column exists and is the last column
  target_col <- colnames(data)[ncol(data)]
  if (target_col != "target") {
    stop("The last column must be 'target'.")
  }
  
  # Step 3: Split the data by target label
  unique_labels <- unique(data$target)
  synthetic_data <- data.frame()
  
  number_labels <- length(unique_labels)
  
  K_index <- 1:K_max
  mod_names <- mclust.options("emModelNames")
  
  BICs <- vector(mode = "list", length = number_labels)
  GMM_Fit <- vector(mode = "list", length = number_labels)
  clust <- vector(mode = "list", length = number_labels)
  mod_l <- vector(mode = "list", length = number_labels)
  
  # Creating the vector containing the number of mixture components
  # for each label.
  K_l <- numeric(number_labels)
  
  for (l in 1:number_labels) {
    
    BICs[[l]] <- data.frame(expand.grid(K_index, mod_names), BIC=NA)
    colnames(BICs[[l]]) <- c("K", "Model", "BIC")
    label <- unique_labels[l]
    
    
    # Subset data by each class label
    subset_data <- subset(data, target == label, select = -target)
    
    
    
    tt <- 0
    for(VSO in 1:length(mod_names)){
      for(K in K_index){
        tt <- tt+1
        
        # Step 4: Fit a GMM model to the subset data
        models_Fit_l <- 
          Mclust(subset_data, G = K, modelNames=mod_names[VSO], verbose=F)
        
        if(is.null(models_Fit_l)) break
        BICs[[l]]$BIC[tt] <- BIC(models_Fit_l)
      }
    }
    
    #Selecting the pair model+K minimizing the BIC criterion. 
    
    K_l[l] <- first(BICs[[l]][which(BICs[[l]]$BIC == min(BICs[[l]]$BIC, na.rm = T)),"K"])
    
    mod_l[l] <- 
      as.character(first(BICs[[l]][which(BICs[[l]]$BIC == min(BICs[[l]]$BIC, na.rm = T)),"Model"]))

    GMM_Fit[[l]] <- Mclust(subset_data, G = K_l[l], 
                           modelNames=mod_l[[l]], verbose=F)
    
    print(GMM_Fit[[l]])
    # Model-based clustering:
    clust[[l]] <-
      summary( GMM_Fit[[l]])$classification
  }
  
  
  
  # Step 5: Generate synthetic data points using the fitted GMM
  for(l in 1:number_labels){
    label <- unique_labels[l]
    generated_data <- data.frame()
    
    summ <- summary(GMM_Fit[[l]])
    K <- GMM_Fit[[l]]$G
    
    GMM_mean <- summ$mean
    GMM_var <- summ$variance
    
    p <- summ$pro
    
    num_points <- round(num_samples_per_class * p)
    
    for(k in 1:K){
      sampled_points <- mvtnorm::rmvnorm(num_points[k], 
                                  mean=GMM_mean[,k],
                                  sigma=GMM_var[,,k])
      
      generated_data <- rbind(generated_data, sampled_points)
    }
  
    
    # Add the target label back to the synthetic data
    generated_data <- as.data.frame(generated_data)
    generated_data$target <- label
    
    # Combine synthetic data for this label
    synthetic_data <- rbind(synthetic_data, generated_data)
  }
  print('*********************************** Arrived here 1')
  # Step 6: Write the synthetic dataset to a new CSV file
  colnames(synthetic_data) <- c(colnames(subset_data), "target")
  write_csv(synthetic_data, param2)
  print('*********************************** Arrived here 2')
  return(paste("Synthetic data saved to", param2))
}

result <- generate_synthetic_data(param1, param2, param3)
