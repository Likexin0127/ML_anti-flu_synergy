# -----------------------------
# 1. Load required libraries
# -----------------------------
library(survival)
library(randomForestSRC)
library(glmnet)
library(plsRcox)
library(superpc)
library(gbm)
library(CoxBoost)
library(survivalsvm)
library(dplyr)
library(tibble)
library(BART)
library(miscTools)
library(compareC)
library(ggplot2)
library(ggsci)
library(tidyr)
library(ggbreak)
library(randomForest)
library(caret)
library(pROC)
library(caTools)
library(rms)
library(reshape)
library(reshape2)
library(e1071)
library(mlbench)
library(xgboost)
library(MASS)
library(Matrix)
library(plsRglm)
library(pls)
library(plsdof)

# ----------------------------------------------------------
# Helper: empty results container
# ----------------------------------------------------------
rs <- data.frame(Model = character(), R = numeric(), P = numeric())

# ----------------------------------------------------------
# 1. Random Forest (RSF)
# ----------------------------------------------------------
fit <- randomForest(IC50 ~ .,
                    data = morgan_drug_ic50[1:15, ],
                    ntree = 400,
                    mtry = 1293,
                    importance = TRUE)

y_pred <- predict(fit, newdata = morgan_drug_ic50[16:20, ])
R_pearson <- cor.test(y_pred, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RSF", R = R_pearson$estimate, P = R_pearson$p.value))

# ----------------------------------------------------------
# 2. RF -> Variable Importance -> GBM
# ----------------------------------------------------------
importance_otu <- data.frame(importance(fit), check.names = FALSE)
importance_otu <- importance_otu[order(importance_otu$IncNodePurity, decreasing = TRUE), ]
top_vars <- row.names(importance_otu[1:100, ])

est_dd1 <- morgan_drug_ic50[c("IC50", top_vars)]
expression1 <- est_dd1[, -1]

fit_gbm <- gbm(IC50 ~ .,
               data = est_dd1,
               distribution = "gaussian",
               n.trees = 10000,
               interaction.depth = 6,
               n.minobsinnode = 10,
               shrinkage = 0.01,
               cv.folds = 10,
               n.cores = 10)

best_ntree <- which.min(fit_gbm$cv.error)
fit_gbm_final <- gbm(Camptothecin_1003 ~ .,
                     data = est_dd1,
                     distribution = "gaussian",
                     n.trees = best_ntree,
                     interaction.depth = 3,
                     n.minobsinnode = 10,
                     shrinkage = 0.01,
                     cv.folds = 10,
                     n.cores = 6)

y_pred_gbm <- predict(fit_gbm_final, expression1, n.trees = best_ntree, type = "link")
R_gbm <- cor.test(y_pred_gbm, GDSC2_Res[1:100, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RF + GBM", R = R_gbm$estimate, P = R_gbm$p.value))

# ----------------------------------------------------------
# 3. RF -> Variable Importance -> SVM
# ----------------------------------------------------------
fit_svm <- svm(IC50 ~ ., data = est_dd1[1:15, ],
               type = "eps-regression", kernel = "linear")
y_pred_svm <- predict(fit_svm, est_dd1[16:20, ])
R_svm <- cor.test(y_pred_svm, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RF + SVM", R = R_svm$estimate, P = R_svm$p.value))

# ----------------------------------------------------------
# 4. RF -> Variable Importance -> Elastic Net (various alpha)
# ----------------------------------------------------------
x_mat <- as.matrix(est_dd1[, -1])
y_vec <- as.matrix(est_dd1[, 1])

for (alpha in seq(0.1, 0.9, 0.1)) {
  set.seed(seed)
  fit_enet <- cv.glmnet(x_mat[1:15, ], y_vec[1:15, ], alpha = alpha, nfolds = 10)
  y_pred_enet <- predict(fit_enet, newx = x_mat[16:20, ], s = fit_enet$lambda.min, type = "link")
  R_enet <- cor.test(y_pred_enet, est_dd1[16:20, 1], method = "pearson")
  rs <- rbind(rs,
              data.frame(Model = paste0("RF + Enet[α=", alpha, "]"),
                         R = R_enet$estimate,
                         P = R_enet$p.value))
}

# ----------------------------------------------------------
# 5. RF -> Variable Importance -> Ridge
# ----------------------------------------------------------
fit_ridge <- glmnet(x_mat[1:15, ], y_vec[1:15, ], alpha = 0)
cv_ridge <- cv.glmnet(x_mat[1:15, ], y_vec[1:15, ], nfolds = 10, type.measure = "deviance")
y_pred_ridge <- predict(fit_ridge, newx = x_mat[16:20, ], s = cv_ridge$lambda.min, type = "response")
R_ridge <- cor.test(y_pred_ridge, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RF + Ridge", R = R_ridge$estimate, P = R_ridge$p.value))

# ----------------------------------------------------------
# 6. RF -> Variable Importance -> glmboost
# ----------------------------------------------------------
fit_gmboost <- train(IC50 ~ ., data = est_dd1[1:15, ], method = "glmboost")
y_pred_gmboost <- predict(fit_gmboost, est_dd1[16:20, -1])
R_gmboost <- cor.test(y_pred_gmboost, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RF + Glmboost", R = R_gmboost$estimate, P = R_gmboost$p.value))

# ----------------------------------------------------------
# 7. RF -> Variable Importance -> xgboost
# ----------------------------------------------------------
train_data <- list(data = Matrix(data.matrix(est_dd1[, -1]), sparse = TRUE),
                   label = as.numeric(est_dd1[, 1]))
dtrain <- xgb.DMatrix(data = train_data$data, label = train_data$label)

fit_xgb <- xgboost(data = dtrain[1:15, ],
                   objective = "reg:squarederror",
                   eval_metric = "rmse",
                   max_depth = 15,
                   nrounds = 15,
                   subsample = 0.5,
                   colsample_bytree = 0.5,
                   nthread = 3)

y_pred_xgb <- predict(fit_xgb, dtrain[16:20, ])
R_xgb <- cor.test(y_pred_xgb, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RF + xgboost", R = R_xgb$estimate, P = R_xgb$p.value))

# ----------------------------------------------------------
# 8. RF -> Variable Importance -> plsRglm
# ----------------------------------------------------------
scaled_data <- scale(est_dd1)
fit_pls <- plsr(IC50 ~ ., data = est_dd1[1:15, ], validation = "CV", ncomp = 3)
y_pred_pls <- predict(fit_pls, ncomp = 3, newdata = est_dd1[16:20, ])
R_pls <- cor.test(y_pred_pls, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "RF + plsRglm", R = R_pls$estimate, P = R_pls$p.value))

# ----------------------------------------------------------
# 9. Pure Elastic Net (alpha sweep)
# ----------------------------------------------------------
x_all <- as.matrix(morgan_drug_ic50[, 1:167])
y_all <- as.matrix(morgan_drug_ic50[, 168])

for (alpha in seq(0.1, 0.9, 0.1)) {
  set.seed(seed)
  fit_enet_all <- cv.glmnet(x_all, y_all, alpha = alpha, nfolds = 10)
  y_pred_enet_all <- predict(fit_enet_all, newx = x_all[16:20, ], s = fit_enet_all$lambda.min, type = "link")
  R_enet_all <- cor.test(y_pred_enet_all, est_dd1[16:20, 1], method = "pearson")
  rs <- rbind(rs,
              data.frame(Model = paste0("Enet[α=", alpha, "]"),
                         R = R_enet_all$estimate,
                         P = R_enet_all$p.value))
}

# ----------------------------------------------------------
# 10. Pure GBM
# ----------------------------------------------------------
fit_gbm_all <- gbm(Camptothecin_1003 ~ .,
                   data = GDSC,
                   distribution = "gaussian",
                   n.trees = best_ntree,
                   interaction.depth = 3,
                   n.minobsinnode = 10,
                   shrinkage = 0.01,
                   cv.folds = 10,
                   n.cores = 6)

y_pred_gbm_all <- predict(fit_gbm_all, as.data.frame(expression), n.trees = best_ntree, type = "link")
R_gbm_all <- cor.test(y_pred_gbm_all[1:100], est_dd1[, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "GBM", R = R_gbm_all$estimate, P = R_gbm_all$p.value))

# ----------------------------------------------------------
# 11. Pure Ridge
# ----------------------------------------------------------
fit_ridge_all <- cv.glmnet(x_all[1:15, ], y_all[1:15, ], nfolds = 10, alpha = 0)
y_pred_ridge_all <- predict(fit_ridge_all, newx = x_all[16:20, ], s = fit_ridge_all$lambda.min, type = "response")
R_ridge_all <- cor.test(y_pred_ridge_all, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "Ridge", R = R_ridge_all$estimate, P = R_ridge_all$p.value))

# ----------------------------------------------------------
# 12. Pure LASSO
# ----------------------------------------------------------
fit_lasso_all <- cv.glmnet(x_all[1:15, ], y_all[1:15, ], nfolds = 10, alpha = 1)
y_pred_lasso_all <- predict(fit_lasso_all, newx = x_all[16:20, ], s = fit_lasso_all$lambda.min, type = "response")
R_lasso_all <- cor.test(y_pred_lasso_all, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "Lasso", R = R_lasso_all$estimate, P = R_lasso_all$p.value))

# ----------------------------------------------------------
# 13. LASSO -> Variable Selection -> GBM
# ----------------------------------------------------------
coef_lasso <- coef(fit_lasso_all, s = "lambda.min")
selected_vars <- rownames(coef_lasso)[which(coef_lasso != 0)]
selected_vars <- setdiff(selected_vars, "(Intercept)")
est_lasso <- morgan_drug_ic50[c("IC50", selected_vars)]

fit_lasso_gbm <- gbm(IC50 ~ .,
                     data = est_lasso[1:15, ],
                     distribution = "gaussian",
                     n.trees = 10000,
                     interaction.depth = 3,
                     n.minobsinnode = 10,
                     shrinkage = 0.01,
                     cv.folds = 10,
                     n.cores = 6)

best_lasso_gbm <- which.min(fit_lasso_gbm$cv.error)
fit_lasso_gbm_final <- gbm(Camptothecin_1003 ~ .,
                           data = est_lasso,
                           distribution = "gaussian",
                           n.trees = best_lasso_gbm,
                           interaction.depth = 3,
                           n.minobsinnode = 10,
                           shrinkage = 0.01,
                           cv.folds = 10,
                           n.cores = 6)

y_pred_lasso_gbm <- predict(fit_lasso_gbm_final, as.data.frame(expression), n.trees = best_lasso_gbm, type = "link")
R_lasso_gbm <- cor.test(y_pred_lasso_gbm[1:100], est_dd1[, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "Lasso + GBM", R = R_lasso_gbm$estimate, P = R_lasso_gbm$p.value))

# ----------------------------------------------------------
# 14. SVM (Linear)
# ----------------------------------------------------------
fit_svm_pure <- svm(IC50 ~ ., data = est_lasso[1:15, ], type = "eps-regression", kernel = "linear")
y_pred_svm_pure <- predict(fit_svm_pure, est_lasso[16:20, -1])
R_svm_pure <- cor.test(y_pred_svm_pure, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "SVM", R = R_svm_pure$estimate, P = R_svm_pure$p.value))

# ----------------------------------------------------------
# 15. glmboost
# ----------------------------------------------------------
fit_gmboost_pure <- train(IC50 ~ ., data = est_lasso[1:15, ], method = "glmboost")
y_pred_gmboost_pure <- predict(fit_gmboost_pure, est_lasso[16:20, -1])
R_gmboost_pure <- cor.test(y_pred_gmboost_pure, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "Glmboost", R = R_gmboost_pure$estimate, P = R_gmboost_pure$p.value))

# ----------------------------------------------------------
# 16. xgboost (standalone)
# ----------------------------------------------------------
dtrain_standalone <- xgb.DMatrix(data = Matrix(data.matrix(morgan_drug_ic50[, -168]), sparse = TRUE),
                                 label = as.numeric(morgan_drug_ic50[, 168]))
fit_xgb_standalone <- xgboost(data = dtrain_standalone[1:15, ],
                              objective = "reg:squarederror",
                              eval_metric = "rmse",
                              max_depth = 15,
                              nrounds = 15,
                              subsample = 0.5,
                              colsample_bytree = 0.5,
                              nthread = 3)

y_pred_xgb_standalone <- predict(fit_xgb_standalone, dtrain_standalone[16:20, ])
R_xgb_standalone <- cor.test(y_pred_xgb_standalone, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "xgboost", R = R_xgb_standalone$estimate, P = R_xgb_standalone$p.value))

# ----------------------------------------------------------
# 17. Naive Bayes (for classification)
# ----------------------------------------------------------
morgan_drug_ic50$IC50 <- as.factor(morgan_drug_ic50$IC50)
fit_nb <- naiveBayes(IC50 ~ ., data = morgan_drug_ic50[1:15, ])
y_pred_nb <- predict(fit_nb, morgan_drug_ic50[16:20, ])
R_nb <- cor.test(as.numeric(y_pred_nb), est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "NaiveBayes", R = R_nb$estimate, P = R_nb$p.value))

# ----------------------------------------------------------
# 18. Stepwise GLM (forward / backward)
# ----------------------------------------------------------
fit_glm_full <- glm(IC50 ~ ., data = morgan_drug_ic50[1:15, ], family = gaussian())

fit_step_fwd <- step(fit_glm_full, direction = "forward")
y_pred_fwd <- predict(fit_step_fwd, morgan_drug_ic50[16:20, ])
R_fwd <- cor.test(y_pred_fwd, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "Stepglm[forward]", R = R_fwd$estimate, P = R_fwd$p.value))

fit_step_bwd <- step(fit_glm_full, direction = "backward")
y_pred_bwd <- predict(fit_step_bwd, newdata = GDSC, type = "response")
R_bwd <- cor.test(y_pred_bwd, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "Stepglm[backward]", R = R_bwd$estimate, P = R_bwd$p.value))

# ----------------------------------------------------------
# 19. PLS Regression
# ----------------------------------------------------------
scaled_all <- scale(morgan_drug_ic50[, -168])
fit_pls_all <- plsr(IC50 ~ ., data = morgan_drug_ic50[1:15, ], validation = "CV", ncomp = 3)
y_pred_pls_all <- predict(fit_pls_all, ncomp = 3, newdata = morgan_drug_ic50[16:20, ])
R_pls_all <- cor.test(y_pred_pls_all, est_dd1[16:20, 1], method = "pearson")
rs <- rbind(rs, data.frame(Model = "plsRglm", R = R_pls_all$estimate, P = R_pls_all$p.value))

# ----------------------------------------------------------
# Final results
# ----------------------------------------------------------
print(rs)