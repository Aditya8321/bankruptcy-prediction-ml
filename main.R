# ==========================================
# Bankruptcy Prediction (Stable Version)
# Logistic + LASSO + Random Forest
# With Feature Selection + Debugging
# ==========================================

rm(list = ls())
options(repos = c(CRAN = "https://cloud.r-project.org"))

cat("=== Starting Bankruptcy Pipeline ===\n\n")

# -------------------------------
# Packages
# -------------------------------
pkgs <- c(
  "dplyr","tidyr","ggplot2",
  "caret","pROC",
  "glmnet","ranger"
)

cat("Loading packages...\n")

for(p in pkgs){
  if(!require(p, character.only = TRUE)){
    install.packages(p, dependencies = TRUE)
    library(p, character.only = TRUE)
  }
}

cat("All packages loaded.\n\n")

set.seed(123)

# -------------------------------
# Paths
# -------------------------------
data_file <- "Data/Bankruptcy_Unidentified.csv"
plot_dir <- "Plots"

if(!dir.exists(plot_dir)) dir.create(plot_dir)

# -------------------------------
# 1) Load Data
# -------------------------------
cat("Loading data...\n")

df <- read.csv(data_file, stringsAsFactors = FALSE)

df[df=="?"] <- NA

# Drop ID column
if("Id" %in% colnames(df)) df$Id <- NULL

# Target
df$Bankrupt <- factor(df$Bankrupt, levels=c(0,1))

# Convert predictors to numeric
pred_cols <- setdiff(colnames(df),"Bankrupt")

for(c in pred_cols){
  df[[c]] <- suppressWarnings(as.numeric(df[[c]]))
}

# Remove rows with missing target
df <- df %>% filter(!is.na(Bankrupt))

cat("Rows:",nrow(df)," Cols:",ncol(df),"\n\n")

# -------------------------------
# 2) Train / Test Split
# -------------------------------
cat("Splitting data...\n")

idx <- createDataPartition(df$Bankrupt,p=0.8,list=FALSE)

train_raw <- df[idx,]
test_raw  <- df[-idx,]

cat("Train:",nrow(train_raw),
    " Test:",nrow(test_raw),"\n\n")

# -------------------------------
# 3) Preprocessing
# -------------------------------
cat("Preprocessing (impute + scale)...\n")

pp <- preProcess(
  train_raw %>% select(-Bankrupt),
  method=c("medianImpute","center","scale")
)

x_train <- predict(pp,train_raw %>% select(-Bankrupt))
x_test  <- predict(pp,test_raw %>% select(-Bankrupt))

y_train <- train_raw$Bankrupt
y_test  <- test_raw$Bankrupt

train <- data.frame(x_train,Bankrupt=y_train)
test  <- data.frame(x_test,Bankrupt=y_test)

# Convert to Yes/No for caret
train$Bankrupt <- factor(ifelse(train$Bankrupt==1,"Yes","No"))
test$Bankrupt  <- factor(ifelse(test$Bankrupt==1,"Yes","No"))

cat("Preprocessing done.\n\n")

# =====================================================
# 4) Feature Filter 1: Near-Zero Variance
# =====================================================
cat("Removing near-zero variance features...\n")

nzv <- nearZeroVar(train %>% select(-Bankrupt))

if(length(nzv)>0){
  train <- train[,-nzv]
  test  <- test[,-nzv]
}

cat("Removed:",length(nzv),
    " Remaining:",ncol(train)-1,"\n\n")

# =====================================================
# 5) Feature Filter 2: High Correlation
# =====================================================
cat("Removing highly correlated features...\n")

corr_mat <- cor(train %>% select(-Bankrupt))

high_corr <- findCorrelation(corr_mat, cutoff=0.90)

if(length(high_corr)>0){
  train <- train[,-high_corr]
  test  <- test[,-high_corr]
}

cat("Removed:",length(high_corr),
    " Remaining:",ncol(train)-1,"\n\n")

# -------------------------------
# Metrics
# -------------------------------
compute_metrics <- function(y_true, prob){

  pred <- ifelse(prob>=0.5,"1","0")

  pred <- factor(pred,levels=c("0","1"))
  y_true <- factor(y_true,levels=c("0","1"))

  cm <- confusionMatrix(pred,y_true,positive="1")

  roc_obj <- roc(y_true,prob,levels=c("0","1"))

  list(
    acc = cm$overall["Accuracy"],
    prec = cm$byClass["Precision"],
    rec = cm$byClass["Recall"],
    f1 = cm$byClass["F1"],
    auc = auc(roc_obj),
    roc = roc_obj
  )
}

ctrl <- trainControl(
  method="cv",
  number=5,
  classProbs=TRUE,
  summaryFunction=twoClassSummary
)

# -------------------------------
# 6) Logistic Regression
# -------------------------------
cat("Training Logistic Regression...\n")
t1 <- Sys.time()

m_logit <- train(
  Bankrupt~.,
  data=train,
  method="glm",
  family=binomial(),
  trControl=ctrl,
  metric="ROC"
)

p_logit <- predict(m_logit,test,type="prob")[,"Yes"]

met_logit <- compute_metrics(
  ifelse(test$Bankrupt=="Yes","1","0"),
  p_logit
)

cat("Logistic DONE:",
    round(difftime(Sys.time(),t1,"mins"),2),"min\n\n")

# -------------------------------
# 7) LASSO
# -------------------------------
cat("Training LASSO...\n")
t2 <- Sys.time()

m_lasso <- train(
  Bankrupt~.,
  data=train,
  method="glmnet",
  trControl=ctrl,
  metric="ROC",
  tuneGrid=expand.grid(
    alpha=1,
    lambda=10^seq(-3,0,length=40)
  )
)

p_lasso <- predict(m_lasso,test,type="prob")[,"Yes"]

met_lasso <- compute_metrics(
  ifelse(test$Bankrupt=="Yes","1","0"),
  p_lasso
)

cat("LASSO DONE:",
    round(difftime(Sys.time(),t2,"mins"),2),"min\n\n")

# -------------------------------
# 8) Random Forest
# -------------------------------
cat("Training Random Forest...\n")
t3 <- Sys.time()

m_rf <- train(
  Bankrupt~.,
  data=train,
  method="ranger",
  trControl=ctrl,
  metric="ROC",
  tuneLength=6,
  importance="impurity"
)

p_rf <- predict(m_rf,test,type="prob")[,"Yes"]

met_rf <- compute_metrics(
  ifelse(test$Bankrupt=="Yes","1","0"),
  p_rf
)

cat("RF DONE:",
    round(difftime(Sys.time(),t3,"mins"),2),"min\n\n")

# -------------------------------
# 9) Results Table
# -------------------------------
cat("Building results table...\n")

results <- data.frame(
  Model=c("Logistic","LASSO","RandomForest"),
  AUC=c(met_logit$auc,met_lasso$auc,met_rf$auc),
  Accuracy=c(met_logit$acc,met_lasso$acc,met_rf$acc),
  Precision=c(met_logit$prec,met_lasso$prec,met_rf$prec),
  Recall=c(met_logit$rec,met_lasso$rec,met_rf$rec),
  F1=c(met_logit$f1,met_lasso$f1,met_rf$f1)
)

print(results)

write.csv(results,"model_comparison_results.csv",row.names=FALSE)

cat("Saved: model_comparison_results.csv\n\n")

# -------------------------------
# 10) ROC Plot
# -------------------------------
cat("Saving ROC plot...\n")

roc_df <- function(r,name){
  data.frame(
    fpr=1-r$specificities,
    tpr=r$sensitivities,
    model=name
  )
}

roc_all <- bind_rows(
  roc_df(met_logit$roc,"Logistic"),
  roc_df(met_lasso$roc,"LASSO"),
  roc_df(met_rf$roc,"RF")
)

p <- ggplot(roc_all,aes(fpr,tpr,color=model))+
  geom_line(size=1)+
  geom_abline(linetype="dashed")+
  theme_minimal()+
  labs(title="ROC Curves",x="FPR",y="TPR")

ggsave("Plots/ROC_Curves.png",p,width=8,height=6,dpi=200)

cat("Saved: Plots/ROC_Curves.png\n\n")

# -------------------------------
# END
# -------------------------------
cat("=== PIPELINE COMPLETE ===\n")