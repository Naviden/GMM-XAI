
#Import of relevant packages and definition of some functions.

library(readr)
library(mclust)
library(mnormt)
library(DescTools)
library(dplyr)

#Data import, graphical representation, and subsetting.

data <- read_csv("G:/Il mio Drive/Progetti/XIA/III_2.csv")
table(data$z)


plot(data$x, data$y, col=as.factor(data$z), pch=20, main="Case II")
data1 <- subset(data, subset = z =="a", select = -z)
data2 <- subset(data, subset = z =="b", select = -z)




# Fitting several GMMs with different number
# of mixture components on both the subsets.

K_index <- 1:10
mod_names <- mclust.options("emModelNames")

BIC_a <- 
  data.frame(expand.grid(K_index, mod_names), BIC=NA, min_SKL=NA)
BIC_b <- 
  data.frame(expand.grid(K_index, mod_names), BIC=NA, min_SKL=NA)

colnames(BIC_a) <- colnames(BIC_b) <- c("K", "Model", "BIC", "min_SKL")

tt <- 0
for(VSO in 1:14){
  for(K in K_index){
    tt <- tt+1
    
    models_Fit_1 <- 
      Mclust(data1, G = K, modelNames=mod_names[VSO], verbose=F)
    models_Fit_2 <- 
      Mclust(data2, G = K, modelNames=mod_names[VSO], verbose=F)
    
    BIC_a$BIC[tt] <- BIC(models_Fit_1)
    BIC_b$BIC[tt] <- BIC(models_Fit_2)
    
  }
}

#Selecting the pair model+K minimizing the BIC criterion. 

BIC_a[which(BIC_a$BIC == min(BIC_a$BIC)),]
BIC_a[which(BIC_b$BIC == min(BIC_b$BIC)),]


#Then, we fit a global GMM by assuming $K = K_a + K_b$ 
#mixture components and known allocations 
#(i.e., relying on the previous model-based clustering).

K_a <- last(BIC_a[which(BIC_a$BIC == min(BIC_a$BIC)),"K"])
K_b <- last(BIC_a[which(BIC_b$BIC == min(BIC_b$BIC)),"K"])

mod_a <- 
  as.character(last(BIC_a[which(BIC_a$BIC == min(BIC_a$BIC)),"Model"]))
mod_b <- 
  as.character(last(BIC_a[which(BIC_b$BIC == min(BIC_b$BIC)),"Model"]))

models_Fit_1 <- 
  Mclust(data1, G = K_a, modelNames=mod_a, verbose=F)
models_Fit_2 <- 
  Mclust(data2, G = K_b, modelNames=mod_b, verbose=F)

# Fitting GMM with known allocations:
clust_1 <-
  summary(models_Fit_1)$classification
clust_2 <-
  summary(models_Fit_2)$classification


rGMM <- function(GMM, B){
  out <- matrix(NA, ncol=GMM$d, nrow=B)
  summ <- summary(GMM)
  K <- GMM$G
  
  GMM_mean <- summ$mean
  GMM_var <- summ$variance
   
  p <- summ$pro
  
  for(b in 1:B){
    comp <- sample(1:K, 1, prob=p)
    out[b,] <- mvtnorm::rmvnorm(1, 
                                mean=GMM_mean[,comp],
                                sigma=GMM_var[,,comp])
  }
  
  return(out)
}

sample_1 <- rGMM(models_Fit_1, B=5000)
sample_2 <- rGMM(models_Fit_2, B=5000)

# plot(sample_1, pch=20)
# points(sample_2, pch=20, col=2)


