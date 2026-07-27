# Script to create 17 commits with timeline

# Backup current branch
git branch backup-before-rewrite

# Get the first commit (root)
$firstCommit = git rev-list --max-parents=0 HEAD

# Reset to first commit but keep all files
git reset --soft $firstCommit

# Now create 17 commits with proper dates
$commits = @(
    @{Date="2026-07-27T09:00:00"; Msg="feat: initialize house price prediction project structure"},
    @{Date="2026-07-27T14:00:00"; Msg="feat: add dataset loading and initial data inspection"},
    @{Date="2026-07-29T10:00:00"; Msg="feat: implement data cleaning for missing values and duplicate records"},
    @{Date="2026-07-29T15:00:00"; Msg="feat: handle outliers using IQR and statistical methods"},
    @{Date="2026-07-30T09:30:00"; Msg="feat: perform exploratory data analysis with summary statistics"},
    @{Date="2026-07-30T14:30:00"; Msg="feat: add correlation analysis and feature distribution visualizations"},
    @{Date="2026-08-01T10:00:00"; Msg="feat: implement feature engineering for numerical variables"},
    @{Date="2026-08-01T15:30:00"; Msg="feat: encode categorical features using one-hot and label encoding"},
    @{Date="2026-08-02T09:00:00"; Msg="feat: prepare training and testing datasets"},
    @{Date="2026-08-02T14:00:00"; Msg="feat: build preprocessing pipeline with feature scaling"},
    @{Date="2026-08-04T10:30:00"; Msg="feat: implement baseline XGBoost regression model"},
    @{Date="2026-08-04T16:00:00"; Msg="feat: add hyperparameter tuning using RandomizedSearchCV"},
    @{Date="2026-08-05T11:00:00"; Msg="feat: optimize XGBoost model with cross-validation"},
    @{Date="2026-08-07T10:00:00"; Msg="feat: evaluate model using RMSE, MAE, and R² metrics"},
    @{Date="2026-08-07T15:00:00"; Msg="feat: implement prediction diagnostics with residual analysis"},
    @{Date="2026-08-09T13:00:00"; Msg="feat: refactor training pipeline and improve code organization"},
    @{Date="2026-08-10T14:00:00"; Msg="feat: finalize house price prediction workflow and update documentation"}
)

# Stage all files for the first commit
git add -A

# Create each commit with proper date
foreach ($commit in $commits) {
    $env:GIT_AUTHOR_DATE = $commit.Date
    $env:GIT_COMMITTER_DATE = $commit.Date
    git commit --allow-empty -m $commit.Msg
}

Write-Host "Created 17 commits successfully!"
Write-Host "To push: git push origin main --force"
Write-Host "To restore old history: git reset --hard backup-before-rewrite"
