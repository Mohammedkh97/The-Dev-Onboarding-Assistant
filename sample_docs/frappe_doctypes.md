# Frappe DocTypes — Developer Reference

## What is a DocType?

A DocType is the fundamental building block in Frappe Framework. Every entity in the system — customers, invoices, tasks, settings — is represented as a DocType. Think of it as a model/schema that defines both the database table and the UI form in one place.

## Creating a DocType

1. Navigate to **Setup → DocType → New DocType**
2. Set the module (e.g., `HR`, `Accounts`, `Custom App`)
3. Add fields using the field editor
4. Save — Frappe auto-generates the database table

```python
# Programmatic creation example
frappe.get_doc({
    "doctype": "DocType",
    "name": "Employee Feedback",
    "module": "HR",
    "fields": [
        {"fieldname": "employee", "fieldtype": "Link", "options": "Employee"},
        {"fieldname": "rating", "fieldtype": "Rating"},
        {"fieldname": "comments", "fieldtype": "Text Editor"}
    ]
}).insert()
```

## Field Types

| Field Type | Description | Example |
|---|---|---|
| `Data` | Single-line text | Name, email |
| `Link` | Foreign key to another DocType | `Link → Customer` |
| `Select` | Dropdown selection | Status: Draft / Submitted |
| `Table` | Child table (one-to-many) | Invoice items |
| `Currency` | Monetary value with formatting | Grand Total |
| `Text Editor` | Rich text with HTML | Description |
| `Rating` | Star rating (0–1 scale) | Feedback score |

## Controller Hooks

Each DocType can have a Python controller (`{doctype_name}.py`) with lifecycle hooks:

```python
class EmployeeFeedback(Document):
    def validate(self):
        """Runs before save — use for validation logic."""
        if self.rating < 0.2:
            frappe.throw("Rating must be at least 1 star")

    def on_submit(self):
        """Runs when document is submitted."""
        frappe.sendmail(
            recipients=self.employee_email,
            subject="Feedback Submitted",
            message=f"Your feedback has been recorded. Rating: {self.rating}"
        )

    def on_cancel(self):
        """Runs when a submitted document is cancelled."""
        pass
```

## Permissions

Permissions are set per DocType in the Permission Rules section:

- **Role-based**: Assign read/write/submit/cancel per role
- **User permissions**: Restrict to specific records (e.g., a user can only see their own department's documents)
- **Workflow states**: Permissions can change based on workflow state

## Naming Rules

DocTypes support several naming patterns:

- `autoname = "naming_series:"` — e.g., `HR-FB-.YYYY.-.#####`
- `autoname = "field:employee"` — uses the employee field value
- `autoname = "hash"` — random hash
- `autoname = "format:FB-{employee}-{creation}"` — template-based

## Virtual DocTypes

Virtual DocTypes don't create database tables. They're used for:

- Settings pages (single DocType)
- API-only endpoints
- Aggregation views that pull from multiple tables
