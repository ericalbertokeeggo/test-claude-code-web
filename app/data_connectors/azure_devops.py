"""
Azure DevOps data connector
"""
from typing import List, Dict, Any, Optional
import pandas as pd
from azure.devops.connection import Connection
from msrest.authentication import BasicAuthentication
from loguru import logger
from app.core.config import settings


class AzureDevOpsConnector:
    """Connector for Azure DevOps API"""

    def __init__(
        self,
        organization_url: Optional[str] = None,
        personal_access_token: Optional[str] = None,
        project: Optional[str] = None,
    ):
        """
        Initialize Azure DevOps connector

        Args:
            organization_url: Azure DevOps organization URL
            personal_access_token: Personal Access Token for authentication
            project: Project name
        """
        self.organization_url = organization_url or settings.AZURE_DEVOPS_ORG_URL
        self.personal_access_token = (
            personal_access_token or settings.AZURE_DEVOPS_PAT
        )
        self.project = project or settings.AZURE_DEVOPS_PROJECT

        if not all([self.organization_url, self.personal_access_token, self.project]):
            raise ValueError(
                "Azure DevOps credentials not provided. "
                "Set AZURE_DEVOPS_ORG_URL, AZURE_DEVOPS_PAT, and AZURE_DEVOPS_PROJECT"
            )

        # Create connection
        credentials = BasicAuthentication("", self.personal_access_token)
        self.connection = Connection(
            base_url=self.organization_url, creds=credentials
        )

    def get_work_items(self, wiql_query: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch work items from Azure DevOps

        Args:
            wiql_query: WIQL query to filter work items

        Returns:
            DataFrame with work items
        """
        try:
            # Get work item tracking client
            wit_client = self.connection.clients.get_work_item_tracking_client()

            # Default query if none provided
            if not wiql_query:
                wiql_query = f"""
                SELECT [System.Id], [System.Title], [System.State],
                       [System.AssignedTo], [System.CreatedDate],
                       [System.WorkItemType], [System.Tags]
                FROM WorkItems
                WHERE [System.TeamProject] = '{self.project}'
                AND [System.State] <> 'Removed'
                """

            # Execute query
            wiql = {"query": wiql_query}
            query_results = wit_client.query_by_wiql(wiql).work_items

            if not query_results:
                logger.warning("No work items found")
                return pd.DataFrame()

            # Get work item IDs
            work_item_ids = [item.id for item in query_results]

            # Fetch full work items (in batches of 200)
            batch_size = 200
            all_work_items = []

            for i in range(0, len(work_item_ids), batch_size):
                batch_ids = work_item_ids[i : i + batch_size]
                work_items = wit_client.get_work_items(ids=batch_ids, expand="All")
                all_work_items.extend(work_items)

            # Convert to DataFrame
            data = []
            for wi in all_work_items:
                item_data = {
                    "id": wi.id,
                    "url": wi.url,
                }
                # Add all fields
                if wi.fields:
                    for key, value in wi.fields.items():
                        # Clean field names (remove System. prefix)
                        clean_key = key.replace("System.", "").replace(".", "_")
                        item_data[clean_key] = value

                data.append(item_data)

            df = pd.DataFrame(data)
            logger.info(f"Retrieved {len(df)} work items from Azure DevOps")
            return df

        except Exception as e:
            logger.error(f"Error fetching work items from Azure DevOps: {e}")
            raise

    def get_pull_requests(self, repository_id: str) -> pd.DataFrame:
        """
        Fetch pull requests from Azure DevOps

        Args:
            repository_id: Repository ID

        Returns:
            DataFrame with pull requests
        """
        try:
            git_client = self.connection.clients.get_git_client()

            # Get pull requests
            pull_requests = git_client.get_pull_requests(
                repository_id=repository_id, project=self.project
            )

            # Convert to DataFrame
            data = []
            for pr in pull_requests:
                data.append(
                    {
                        "pull_request_id": pr.pull_request_id,
                        "title": pr.title,
                        "status": pr.status,
                        "created_by": pr.created_by.display_name
                        if pr.created_by
                        else None,
                        "creation_date": pr.creation_date,
                        "closed_date": pr.closed_date,
                        "source_branch": pr.source_ref_name,
                        "target_branch": pr.target_ref_name,
                    }
                )

            df = pd.DataFrame(data)
            logger.info(f"Retrieved {len(df)} pull requests from Azure DevOps")
            return df

        except Exception as e:
            logger.error(f"Error fetching pull requests from Azure DevOps: {e}")
            raise

    def get_commits(self, repository_id: str, branch: str = "main") -> pd.DataFrame:
        """
        Fetch commits from Azure DevOps

        Args:
            repository_id: Repository ID
            branch: Branch name

        Returns:
            DataFrame with commits
        """
        try:
            git_client = self.connection.clients.get_git_client()

            # Get commits
            commits = git_client.get_commits(
                repository_id=repository_id, project=self.project, search_criteria={}
            )

            # Convert to DataFrame
            data = []
            for commit in commits:
                data.append(
                    {
                        "commit_id": commit.commit_id,
                        "author": commit.author.name if commit.author else None,
                        "author_date": commit.author.date if commit.author else None,
                        "committer": commit.committer.name
                        if commit.committer
                        else None,
                        "comment": commit.comment,
                        "change_counts": commit.change_counts,
                    }
                )

            df = pd.DataFrame(data)
            logger.info(f"Retrieved {len(df)} commits from Azure DevOps")
            return df

        except Exception as e:
            logger.error(f"Error fetching commits from Azure DevOps: {e}")
            raise
