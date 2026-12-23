"""
Exploratory Data Analysis module with comprehensive visualizations.
Uses Matplotlib, Seaborn, and Plotly for interactive and static plots.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging
import warnings

from config import (
    DATA_CONFIG, CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
    FEATURE_DEFINITIONS, REPORTS_DIR, DASHBOARD_CONFIG
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class EDAAnalyzer:
    """Comprehensive EDA for Telco Customer Churn dataset."""
    
    def __init__(self, df: pd.DataFrame, target_col: str = DATA_CONFIG.target_column):
        self.df = df.copy()
        self.target_col = target_col
        self.figures = {}
        
        # Ensure target is binary
        if self.target_col in self.df.columns:
            if self.df[self.target_col].dtype == 'object':
                self.df[self.target_col] = (self.df[self.target_col] == "Yes").astype(int)
    
    def get_churn_distribution(self) -> Dict[str, Any]:
        """Get churn distribution statistics."""
        if self.target_col not in self.df.columns:
            return {}
        
        churn_counts = self.df[self.target_col].value_counts()
        churn_pct = self.df[self.target_col].value_counts(normalize=True) * 100
        
        return {
            "counts": churn_counts.to_dict(),
            "percentages": churn_pct.to_dict(),
            "total": len(self.df),
            "churn_rate": churn_pct.get(1, 0)
        }
    
    def plot_churn_distribution(self, save_path: Optional[Path] = None) -> go.Figure:
        """Plot churn distribution as interactive Plotly figure."""
        dist = self.get_churn_distribution()
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=['Retained (0)', 'Churned (1)'],
            y=[dist['counts'].get(0, 0), dist['counts'].get(1, 0)],
            text=[f"{dist['counts'].get(0, 0):,}", f"{dist['counts'].get(1, 0):,}"],
            textposition='auto',
            marker_color=[DASHBOARD_CONFIG.colors['churn_low'], DASHBOARD_CONFIG.colors['churn_high']],
            name='Count'
        ))
        
        fig.update_layout(
            title="Customer Churn Distribution",
            xaxis_title="Churn Status",
            yaxis_title="Number of Customers",
            template="plotly_white",
            showlegend=False
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['churn_distribution'] = fig
        return fig
    
    def plot_churn_by_categorical(self, column: str, save_path: Optional[Path] = None) -> go.Figure:
        """Plot churn rate by a categorical feature."""
        if column not in self.df.columns or self.target_col not in self.df.columns:
            return go.Figure()
        
        # Calculate churn rate by category
        churn_by_cat = self.df.groupby(column)[self.target_col].agg(['mean', 'count']).reset_index()
        churn_by_cat.columns = [column, 'churn_rate', 'count']
        churn_by_cat['churn_pct'] = churn_by_cat['churn_rate'] * 100
        churn_by_cat = churn_by_cat.sort_values('churn_rate', ascending=True)
        
        fig = go.Figure()
        
        # Bar chart for churn rate
        fig.add_trace(go.Bar(
            x=churn_by_cat[column],
            y=churn_by_cat['churn_pct'],
            text=churn_by_cat['churn_pct'].round(1).astype(str) + '%',
            textposition='auto',
            marker_color=px.colors.sequential.Reds,
            name='Churn Rate %'
        ))
        
        # Add count as secondary axis
        fig.add_trace(go.Scatter(
            x=churn_by_cat[column],
            y=churn_by_cat['count'],
            mode='lines+markers',
            name='Customer Count',
            yaxis='y2',
            line=dict(color='blue', width=2),
            marker=dict(size=8)
        ))
        
        fig.update_layout(
            title=f"Churn Rate by {column}",
            xaxis_title=column,
            yaxis_title="Churn Rate (%)",
            yaxis2=dict(
                title="Customer Count",
                overlaying='y',
                side='right',
                showgrid=False
            ),
            template="plotly_white",
            hovermode='x unified'
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures[f'churn_by_{column}'] = fig
        return fig
    
    def plot_churn_by_numerical(self, column: str, bins: int = 20, 
                                 save_path: Optional[Path] = None) -> go.Figure:
        """Plot churn rate against a numerical feature using bins."""
        if column not in self.df.columns or self.target_col not in self.df.columns:
            return go.Figure()
        
        # Create bins
        df_copy = self.df[[column, self.target_col]].copy()
        df_copy['bin'] = pd.qcut(df_copy[column], q=bins, duplicates='drop')
        
        churn_by_bin = df_copy.groupby('bin', observed=True)[self.target_col].agg(['mean', 'count']).reset_index()
        churn_by_bin.columns = ['bin', 'churn_rate', 'count']
        churn_by_bin['churn_pct'] = churn_by_bin['churn_rate'] * 100
        churn_by_bin['bin_str'] = churn_by_bin['bin'].astype(str)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=churn_by_bin['bin_str'],
            y=churn_by_bin['churn_pct'],
            text=churn_by_bin['churn_pct'].round(1).astype(str) + '%',
            textposition='auto',
            marker_color=px.colors.sequential.Blues,
            name='Churn Rate %'
        ))
        
        fig.add_trace(go.Scatter(
            x=churn_by_bin['bin_str'],
            y=churn_by_bin['count'],
            mode='lines+markers',
            name='Customer Count',
            yaxis='y2',
            line=dict(color='green', width=2),
            marker=dict(size=8)
        ))
        
        fig.update_layout(
            title=f"Churn Rate by {column} (Quantile Bins)",
            xaxis_title=f"{column} Bins",
            yaxis_title="Churn Rate (%)",
            yaxis2=dict(
                title="Customer Count",
                overlaying='y',
                side='right',
                showgrid=False
            ),
            template="plotly_white",
            xaxis_tickangle=-45,
            hovermode='x unified'
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures[f'churn_by_{column}'] = fig
        return fig
    
    def plot_tenure_churn_analysis(self, save_path: Optional[Path] = None) -> go.Figure:
        """Detailed tenure vs churn analysis."""
        if 'tenure' not in self.df.columns or self.target_col not in self.df.columns:
            return go.Figure()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Tenure Distribution by Churn Status",
                "Churn Rate by Tenure (Monthly)",
                "Cumulative Churn Rate",
                "Tenure Box Plot by Churn"
            ),
            specs=[[{"secondary_y": True}, {"secondary_y": True}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # 1. Tenure distribution by churn status (histogram)
        for churn_val, name, color in [(0, 'Retained', DASHBOARD_CONFIG.colors['churn_low']), 
                                        (1, 'Churned', DASHBOARD_CONFIG.colors['churn_high'])]:
            subset = self.df[self.df[self.target_col] == churn_val]['tenure']
            fig.add_trace(
                go.Histogram(x=subset, name=name, opacity=0.7, nbinsx=30, 
                           marker_color=color, legendgroup=name),
                row=1, col=1
            )
        
        # 2. Churn rate by tenure (monthly)
        tenure_churn = self.df.groupby('tenure')[self.target_col].agg(['mean', 'count']).reset_index()
        tenure_churn.columns = ['tenure', 'churn_rate', 'count']
        tenure_churn['churn_pct'] = tenure_churn['churn_rate'] * 100
        
        fig.add_trace(
            go.Bar(x=tenure_churn['tenure'], y=tenure_churn['churn_pct'],
                   name='Churn Rate %', marker_color='red', opacity=0.7, legendgroup='rate'),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=tenure_churn['tenure'], y=tenure_churn['count'],
                       mode='lines', name='Count', line=dict(color='blue'),
                       yaxis='y2', legendgroup='count'),
            row=1, col=2, secondary_y=True
        )
        
        # 3. Cumulative churn rate
        tenure_churn = tenure_churn.sort_values('tenure')
        tenure_churn['cum_churn'] = tenure_churn['churn_rate'].expanding().mean() * 100
        tenure_churn['cum_count'] = tenure_churn['count'].expanding().sum()
        
        fig.add_trace(
            go.Scatter(x=tenure_churn['tenure'], y=tenure_churn['cum_churn'],
                       mode='lines', name='Cumulative Churn %', line=dict(color='purple', width=3)),
            row=2, col=1
        )
        
        # 4. Box plot
        for churn_val, name, color in [(0, 'Retained', DASHBOARD_CONFIG.colors['churn_low']), 
                                        (1, 'Churned', DASHBOARD_CONFIG.colors['churn_high'])]:
            subset = self.df[self.df[self.target_col] == churn_val]['tenure']
            fig.add_trace(
                go.Box(y=subset, name=name, marker_color=color, boxpoints='outliers'),
                row=2, col=2
            )
        
        fig.update_layout(
            height=800,
            title="Tenure vs Churn Analysis",
            template="plotly_white",
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['tenure_churn_analysis'] = fig
        return fig
    
    def plot_monthly_charges_analysis(self, save_path: Optional[Path] = None) -> go.Figure:
        """Monthly charges distribution and churn analysis."""
        if 'MonthlyCharges' not in self.df.columns or self.target_col not in self.df.columns:
            return go.Figure()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Monthly Charges Distribution by Churn",
                "Churn Rate by Monthly Charges",
                "Monthly Charges Box Plot by Churn",
                "Monthly Charges vs Tenure (colored by Churn)"
            )
        )
        
        # 1. Distribution
        for churn_val, name, color in [(0, 'Retained', DASHBOARD_CONFIG.colors['churn_low']), 
                                        (1, 'Churned', DASHBOARD_CONFIG.colors['churn_high'])]:
            subset = self.df[self.df[self.target_col] == churn_val]['MonthlyCharges']
            fig.add_trace(
                go.Histogram(x=subset, name=name, opacity=0.7, nbinsx=30,
                           marker_color=color, legendgroup=name, showlegend=True),
                row=1, col=1
            )
        
        # 2. Churn rate by charges (binned)
        df_copy = self.df[['MonthlyCharges', self.target_col]].copy()
        df_copy['charge_bin'] = pd.qcut(df_copy['MonthlyCharges'], q=15, duplicates='drop')
        charge_churn = df_copy.groupby('charge_bin', observed=True)[self.target_col].agg(['mean', 'count']).reset_index()
        charge_churn.columns = ['bin', 'churn_rate', 'count']
        charge_churn['churn_pct'] = charge_churn['churn_rate'] * 100
        charge_churn['bin_mid'] = charge_churn['bin'].apply(lambda x: (x.left + x.right) / 2)
        
        fig.add_trace(
            go.Scatter(x=charge_churn['bin_mid'], y=charge_churn['churn_pct'],
                       mode='lines+markers', name='Churn Rate %', 
                       line=dict(color='red', width=3), marker=dict(size=8)),
            row=1, col=2
        )
        
        # 3. Box plot
        for churn_val, name, color in [(0, 'Retained', DASHBOARD_CONFIG.colors['churn_low']), 
                                        (1, 'Churned', DASHBOARD_CONFIG.colors['churn_high'])]:
            subset = self.df[self.df[self.target_col] == churn_val]['MonthlyCharges']
            fig.add_trace(
                go.Box(y=subset, name=name, marker_color=color, boxpoints='outliers',
                       showlegend=False),
                row=2, col=1
            )
        
        # 4. Scatter: MonthlyCharges vs Tenure colored by Churn
        fig.add_trace(
            go.Scatter(
                x=self.df[self.df[self.target_col] == 0]['tenure'],
                y=self.df[self.df[self.target_col] == 0]['MonthlyCharges'],
                mode='markers', name='Retained',
                marker=dict(color=DASHBOARD_CONFIG.colors['churn_low'], size=5, opacity=0.5),
                showlegend=False
            ),
            row=2, col=2
        )
        fig.add_trace(
            go.Scatter(
                x=self.df[self.df[self.target_col] == 1]['tenure'],
                y=self.df[self.df[self.target_col] == 1]['MonthlyCharges'],
                mode='markers', name='Churned',
                marker=dict(color=DASHBOARD_CONFIG.colors['churn_high'], size=5, opacity=0.7),
                showlegend=False
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            title="Monthly Charges Analysis",
            template="plotly_white"
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['monthly_charges_analysis'] = fig
        return fig
    
    def plot_correlation_heatmap(self, save_path: Optional[Path] = None, 
                                  method: str = 'pearson') -> go.Figure:
        """Plot correlation heatmap for numerical features."""
        # Select numerical columns
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_col in num_cols:
            num_cols.remove(self.target_col)
        
        if len(num_cols) < 2:
            return go.Figure()
        
        corr_matrix = self.df[num_cols].corr(method=method)
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title=f"Feature Correlation Heatmap ({method.capitalize()})",
            template="plotly_white",
            width=800,
            height=800
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['correlation_heatmap'] = fig
        return fig
    
    def plot_target_correlations(self, save_path: Optional[Path] = None, 
                                  top_n: int = 15) -> go.Figure:
        """Plot correlations with target variable."""
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_col not in num_cols:
            return go.Figure()
        
        correlations = self.df[num_cols].corr()[self.target_col].drop(self.target_col)
        correlations = correlations.abs().sort_values(ascending=False).head(top_n)
        correlations_signed = self.df[num_cols].corr()[self.target_col].loc[correlations.index]
        
        colors = ['red' if c < 0 else 'blue' for c in correlations_signed]
        
        fig = go.Figure(go.Bar(
            x=correlations_signed.values,
            y=correlations_signed.index,
            orientation='h',
            marker_color=colors,
            text=correlations_signed.values.round(3),
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f"Top {top_n} Feature Correlations with {self.target_col}",
            xaxis_title="Correlation Coefficient",
            yaxis_title="Feature",
            template="plotly_white",
            height=max(400, top_n * 30),
            yaxis=dict(autorange="reversed")
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['target_correlations'] = fig
        return fig
    
    def plot_categorical_churn_grid(self, columns: List[str], 
                                     save_path: Optional[Path] = None) -> go.Figure:
        """Plot churn rates for multiple categorical features in a grid."""
        valid_cols = [c for c in columns if c in self.df.columns and c != self.target_col]
        if not valid_cols:
            return go.Figure()
        
        n_cols = min(3, len(valid_cols))
        n_rows = (len(valid_cols) + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=[f"Churn Rate by {c}" for c in valid_cols],
            vertical_spacing=0.1
        )
        
        for idx, col in enumerate(valid_cols):
            row = idx // n_cols + 1
            col_idx = idx % n_cols + 1
            
            churn_by_cat = self.df.groupby(col)[self.target_col].mean().reset_index()
            churn_by_cat.columns = [col, 'churn_rate']
            churn_by_cat['churn_pct'] = churn_by_cat['churn_rate'] * 100
            churn_by_cat = churn_by_cat.sort_values('churn_rate')
            
            fig.add_trace(
                go.Bar(
                    x=churn_by_cat[col],
                    y=churn_by_cat['churn_pct'],
                    marker_color=px.colors.sequential.Reds,
                    showlegend=False,
                    text=churn_by_cat['churn_pct'].round(1).astype(str) + '%',
                    textposition='auto'
                ),
                row=row, col=col_idx
            )
        
        fig.update_layout(
            height=300 * n_rows,
            title="Churn Rate by Categorical Features",
            template="plotly_white"
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['categorical_churn_grid'] = fig
        return fig
    
    def plot_service_analysis(self, save_path: Optional[Path] = None) -> go.Figure:
        """Analyze churn by service subscriptions."""
        service_cols = [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        service_cols = [c for c in service_cols if c in self.df.columns]
        
        if not service_cols or self.target_col not in self.df.columns:
            return go.Figure()
        
        # Calculate churn rate for each service
        service_churn = []
        for col in service_cols:
            for val in self.df[col].unique():
                subset = self.df[self.df[col] == val]
                if len(subset) > 10:  # Minimum sample size
                    service_churn.append({
                        'service': col,
                        'value': val,
                        'churn_rate': subset[self.target_col].mean() * 100,
                        'count': len(subset)
                    })
        
        service_df = pd.DataFrame(service_churn)
        
        fig = px.bar(
            service_df, x='service', y='churn_rate', color='value',
            title="Churn Rate by Service Subscription",
            labels={'churn_rate': 'Churn Rate (%)', 'service': 'Service', 'value': 'Subscription'},
            template="plotly_white",
            barmode='group'
        )
        
        fig.update_layout(height=600, xaxis_tickangle=-45)
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['service_analysis'] = fig
        return fig
    
    def generate_all_plots(self, output_dir: Optional[Path] = None) -> Dict[str, go.Figure]:
        """Generate all EDA plots and save to directory."""
        if output_dir is None:
            output_dir = REPORTS_DIR / "eda_plots"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Generating all EDA plots...")
        
        # Core plots
        self.plot_churn_distribution(output_dir / "churn_distribution.html")
        
        # Categorical features
        cat_features = [c for c in CATEGORICAL_FEATURES if c in self.df.columns]
        for col in cat_features:
            if col != self.target_col:
                self.plot_churn_by_categorical(col, output_dir / f"churn_by_{col}.html")
        
        # Numerical features
        num_features = [c for c in NUMERICAL_FEATURES if c in self.df.columns]
        for col in num_features:
            self.plot_churn_by_numerical(col, save_path=output_dir / f"churn_by_{col}.html")
        
        # Special analyses
        self.plot_tenure_churn_analysis(output_dir / "tenure_churn_analysis.html")
        self.plot_monthly_charges_analysis(output_dir / "monthly_charges_analysis.html")
        self.plot_correlation_heatmap(output_dir / "correlation_heatmap.html")
        self.plot_target_correlations(output_dir / "target_correlations.html")
        self.plot_categorical_churn_grid(cat_features[:9], output_dir / "categorical_churn_grid.html")
        self.plot_service_analysis(output_dir / "service_analysis.html")
        
        logger.info(f"All EDA plots saved to {output_dir}")
        return self.figures
    
    def get_summary_statistics(self) -> Dict[str, Any]:
        """Get comprehensive summary statistics."""
        summary = {
            "dataset_shape": self.df.shape,
            "churn_distribution": self.get_churn_distribution(),
            "missing_values": self.df.isnull().sum().to_dict(),
            "numerical_summary": self.df.select_dtypes(include=[np.number]).describe().to_dict(),
            "categorical_cardinality": {
                col: self.df[col].nunique() 
                for col in self.df.select_dtypes(include=['object']).columns
            }
        }
        
        # Churn rate by key segments
        if self.target_col in self.df.columns:
            key_segments = ['Contract', 'PaymentMethod', 'InternetService', 'SeniorCitizen']
            for seg in key_segments:
                if seg in self.df.columns:
                    summary[f"churn_by_{seg}"] = (
                        self.df.groupby(seg)[self.target_col].mean() * 100
                    ).round(2).to_dict()
        
        return summary


def run_eda(df: pd.DataFrame, output_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, go.Figure]]:
    """
    Run complete EDA and return summary statistics and figures.
    
    Args:
        df: Input DataFrame.
        output_dir: Directory to save plots.
        
    Returns:
        Tuple of (summary_statistics, figures_dict)
    """
    analyzer = EDAAnalyzer(df)
    summary = analyzer.get_summary_statistics()
    figures = analyzer.generate_all_plots(output_dir)
    return summary, figures


if __name__ == "__main__":
    from src.data_loader import DataLoader
    
    try:
        loader = DataLoader()
        df = loader.load_data()
        df = loader.preprocess_initial()
        
        summary, figures = run_eda(df)
        print("EDA Summary:")
        print(f"Dataset shape: {summary['dataset_shape']}")
        print(f"Churn distribution: {summary['churn_distribution']}")
        
    except FileNotFoundError:
        print("Data not found. Skipping test.")