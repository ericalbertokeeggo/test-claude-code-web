"""
Jira data connector
"""
from typing import Optional, List, Dict, Any
import pandas as pd
from jira import JIRA
from loguru import logger
from app.core.config import settings
from datetime import datetime


class JiraConnector:
    """Connector for Jira API"""

    def __init__(
        self,
        jira_url: Optional[str] = None,
        email: Optional[str] = None,
        api_token: Optional[str] = None,
    ):
        """
        Initialize Jira connector

        Args:
            jira_url: Jira instance URL
            email: User email for authentication
            api_token: API token for authentication
        """
        self.jira_url = jira_url or settings.JIRA_URL
        self.email = email or settings.JIRA_EMAIL
        self.api_token = api_token or settings.JIRA_API_TOKEN

        if not all([self.jira_url, self.email, self.api_token]):
            raise ValueError(
                "Jira credentials not provided. "
                "Set JIRA_URL, JIRA_EMAIL, and JIRA_API_TOKEN"
            )

        # Create Jira connection
        try:
            self.jira = JIRA(
                server=self.jira_url,
                basic_auth=(self.email, self.api_token),
            )
            logger.info(f"Connected to Jira: {self.jira_url}")
        except Exception as e:
            logger.error(f"Failed to connect to Jira: {e}")
            raise

    def get_issues(
        self, jql: Optional[str] = None, max_results: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch issues from Jira using JQL

        Args:
            jql: JQL query string
            max_results: Maximum number of results to fetch

        Returns:
            DataFrame with issues
        """
        try:
            # Default JQL if none provided
            if not jql:
                jql = "ORDER BY created DESC"

            # Fetch issues
            issues = []
            start_at = 0
            batch_size = 100

            while len(issues) < max_results:
                batch = self.jira.search_issues(
                    jql, startAt=start_at, maxResults=batch_size, expand="changelog"
                )

                if not batch:
                    break

                issues.extend(batch)
                start_at += batch_size

                if len(batch) < batch_size:
                    break

            # Convert to DataFrame
            data = []
            for issue in issues[:max_results]:
                issue_data = {
                    "issue_key": issue.key,
                    "issue_id": issue.id,
                    "project": issue.fields.project.key,
                    "issue_type": issue.fields.issuetype.name,
                    "summary": issue.fields.summary,
                    "description": issue.fields.description,
                    "status": issue.fields.status.name,
                    "priority": issue.fields.priority.name
                    if issue.fields.priority
                    else None,
                    "reporter": issue.fields.reporter.displayName
                    if issue.fields.reporter
                    else None,
                    "assignee": issue.fields.assignee.displayName
                    if issue.fields.assignee
                    else None,
                    "created": issue.fields.created,
                    "updated": issue.fields.updated,
                    "resolved": issue.fields.resolutiondate,
                    "resolution": issue.fields.resolution.name
                    if issue.fields.resolution
                    else None,
                }

                # Add labels
                if issue.fields.labels:
                    issue_data["labels"] = ",".join(issue.fields.labels)

                # Add components
                if issue.fields.components:
                    issue_data["components"] = ",".join(
                        [c.name for c in issue.fields.components]
                    )

                # Calculate time metrics
                if issue.fields.created and issue.fields.resolutiondate:
                    created_date = datetime.fromisoformat(
                        issue.fields.created.replace("Z", "+00:00")
                    )
                    resolved_date = datetime.fromisoformat(
                        issue.fields.resolutiondate.replace("Z", "+00:00")
                    )
                    issue_data["resolution_time_hours"] = (
                        resolved_date - created_date
                    ).total_seconds() / 3600

                # Add custom fields (if any)
                # You can extend this based on your Jira custom fields
                if hasattr(issue.fields, "customfield_10000"):
                    issue_data["story_points"] = issue.fields.customfield_10000

                data.append(issue_data)

            df = pd.DataFrame(data)
            logger.info(f"Retrieved {len(df)} issues from Jira")
            return df

        except Exception as e:
            logger.error(f"Error fetching issues from Jira: {e}")
            raise

    def get_sprints(self, board_id: int) -> pd.DataFrame:
        """
        Fetch sprints from a Jira board

        Args:
            board_id: Jira board ID

        Returns:
            DataFrame with sprints
        """
        try:
            sprints = self.jira.sprints(board_id)

            data = []
            for sprint in sprints:
                data.append(
                    {
                        "sprint_id": sprint.id,
                        "sprint_name": sprint.name,
                        "state": sprint.state,
                        "start_date": sprint.startDate if hasattr(sprint, "startDate") else None,
                        "end_date": sprint.endDate if hasattr(sprint, "endDate") else None,
                        "complete_date": sprint.completeDate
                        if hasattr(sprint, "completeDate")
                        else None,
                    }
                )

            df = pd.DataFrame(data)
            logger.info(f"Retrieved {len(df)} sprints from Jira")
            return df

        except Exception as e:
            logger.error(f"Error fetching sprints from Jira: {e}")
            raise

    def get_issue_changelog(self, issue_key: str) -> List[Dict[str, Any]]:
        """
        Get changelog for a specific issue

        Args:
            issue_key: Jira issue key

        Returns:
            List of changelog entries
        """
        try:
            issue = self.jira.issue(issue_key, expand="changelog")
            changelog = []

            for history in issue.changelog.histories:
                for item in history.items:
                    changelog.append(
                        {
                            "issue_key": issue_key,
                            "created": history.created,
                            "author": history.author.displayName,
                            "field": item.field,
                            "from_value": item.fromString,
                            "to_value": item.toString,
                        }
                    )

            return changelog

        except Exception as e:
            logger.error(f"Error fetching changelog for {issue_key}: {e}")
            raise

    def get_projects(self) -> pd.DataFrame:
        """
        Get all accessible projects

        Returns:
            DataFrame with projects
        """
        try:
            projects = self.jira.projects()

            data = [
                {
                    "project_key": project.key,
                    "project_name": project.name,
                    "project_id": project.id,
                }
                for project in projects
            ]

            df = pd.DataFrame(data)
            logger.info(f"Retrieved {len(df)} projects from Jira")
            return df

        except Exception as e:
            logger.error(f"Error fetching projects from Jira: {e}")
            raise
