"""
Linear Workspace CLI Helper for Data Mining Project
===================================================
Author: Bouchoucha Mohamed
Workspace: yahia-workspace / Data Mining (DT)
"""

import sys
import json
import urllib.request
import os

API_KEY = os.environ.get("LINEAR_API_KEY", "")
URL = "https://api.linear.app/graphql"
TEAM_ID = "5b217feb-2979-443d-9453-e4bdad25a26f"
PROJECT_ID = "71accc43-b7b5-4ea7-85d1-426a4d1fa038"

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": API_KEY
}

def query(q, variables=None):
    payload = {"query": q}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(URL, data=json.dumps(payload).encode("utf-8"), headers=HEADERS)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def list_issues(limit=15):
    q = """
    query GetIssues($teamId: String!, $first: Int!) {
      team(id: $teamId) {
        issues(first: $first, orderBy: createdAt) {
          nodes {
            identifier
            title
            state { name }
            priority
          }
        }
      }
    }
    """
    res = query(q, {"teamId": TEAM_ID, "first": limit})
    issues = res.get("data", {}).get("team", {}).get("issues", {}).get("nodes", [])
    print(f"\n--- Linear Issues (Total: {len(issues)}) ---")
    for iss in issues:
        print(f"[{iss['identifier']}] ({iss['state']['name']}) {iss['title']}")

def create_issue(title, description="", priority=1):
    q = """
    mutation CreateIssue($input: IssueCreateInput!) {
      issueCreate(input: $input) {
        success
        issue {
          identifier
          title
          url
        }
      }
    }
    """
    variables = {
        "input": {
            "teamId": TEAM_ID,
            "projectId": PROJECT_ID,
            "title": title,
            "description": description,
            "priority": priority
        }
    }
    res = query(q, variables)
    iss = res.get("data", {}).get("issueCreate", {}).get("issue")
    if iss:
        print(f"SUCCESS: Created issue {iss['identifier']}: {iss['title']}")
        print(f"URL: {iss['url']}")
    else:
        print("Error creating issue:", res)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        list_issues()
    elif len(sys.argv) > 2 and sys.argv[1] == "create":
        create_issue(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        list_issues(10)

