"""
Sales Invoice Controller — ERPNext-style DocType controller.

Handles validation, tax calculation, and submission logic
for sales invoices in the Accounts module.
"""

import frappe
from frappe.model.document import Document
from frappe.utils import flt, nowdate, getdate, add_days


class SalesInvoice(Document):
    """Controller for the Sales Invoice DocType."""

    def validate(self):
        """Run all validations before saving."""
        self.validate_customer()
        self.validate_items()
        self.calculate_totals()
        self.set_due_date()
        self.validate_due_date()

    def validate_customer(self):
        """Ensure the customer exists and is not disabled."""
        if not self.customer:
            frappe.throw("Customer is required for Sales Invoice")

        customer_doc = frappe.get_doc("Customer", self.customer)
        if customer_doc.disabled:
            frappe.throw(
                f"Customer {self.customer} is disabled. "
                "Cannot create invoice for disabled customers."
            )

        # Auto-fill customer details
        self.customer_name = customer_doc.customer_name
        self.customer_group = customer_doc.customer_group
        self.territory = customer_doc.territory

    def validate_items(self):
        """Validate invoice line items."""
        if not self.items:
            frappe.throw("At least one item is required")

        for i, item in enumerate(self.items):
            if item.qty <= 0:
                frappe.throw(
                    f"Row {i + 1}: Quantity must be greater than zero"
                )
            if item.rate < 0:
                frappe.throw(
                    f"Row {i + 1}: Rate cannot be negative"
                )

            # Calculate line total
            item.amount = flt(item.qty * item.rate, 2)

    def calculate_totals(self):
        """Calculate subtotal, tax, and grand total."""
        self.net_total = sum(flt(item.amount) for item in self.items)

        # Calculate taxes
        self.total_taxes = 0
        for tax in self.taxes:
            if tax.charge_type == "On Net Total":
                tax.tax_amount = flt(
                    self.net_total * (tax.rate / 100), 2
                )
            elif tax.charge_type == "Actual":
                tax.tax_amount = flt(tax.rate, 2)

            self.total_taxes += tax.tax_amount

        self.grand_total = flt(self.net_total + self.total_taxes, 2)
        self.rounded_total = round(self.grand_total)
        self.rounding_adjustment = flt(
            self.rounded_total - self.grand_total, 2
        )

    def set_due_date(self):
        """Set payment due date based on payment terms."""
        if not self.due_date:
            if self.payment_terms_template:
                terms = frappe.get_doc(
                    "Payment Terms Template",
                    self.payment_terms_template
                )
                credit_days = terms.terms[0].credit_days if terms.terms else 30
            else:
                credit_days = 30

            self.due_date = add_days(
                self.posting_date or nowdate(),
                credit_days
            )

    def validate_due_date(self):
        """Ensure due date is not before the posting date."""
        if getdate(self.due_date) < getdate(self.posting_date or nowdate()):
            frappe.throw(
                "Due Date cannot be before the Posting Date"
            )

    def on_submit(self):
        """Actions to perform when invoice is submitted."""
        self.make_gl_entries()
        self.update_customer_outstanding()
        self.send_invoice_email()

    def make_gl_entries(self):
        """Create General Ledger entries for double-entry accounting."""
        gl_entries = []

        # Debit: Accounts Receivable
        gl_entries.append({
            "account": self.debit_to,
            "party_type": "Customer",
            "party": self.customer,
            "debit": self.grand_total,
            "credit": 0,
            "against": ", ".join(
                [tax.account_head for tax in self.taxes]
            ) if self.taxes else self.income_account
        })

        # Credit: Income Account (per item)
        for item in self.items:
            gl_entries.append({
                "account": item.income_account or self.income_account,
                "debit": 0,
                "credit": item.amount,
                "cost_center": item.cost_center or self.cost_center
            })

        # Credit: Tax accounts
        for tax in self.taxes:
            if tax.tax_amount:
                gl_entries.append({
                    "account": tax.account_head,
                    "debit": 0,
                    "credit": tax.tax_amount
                })

        # Post GL entries
        from erpnext.accounts.general_ledger import make_gl_entries
        make_gl_entries(gl_entries, cancel=False, adv_adj=False)

    def update_customer_outstanding(self):
        """Update the customer's total outstanding balance."""
        frappe.db.sql("""
            UPDATE `tabCustomer`
            SET outstanding_amount = (
                SELECT SUM(outstanding_amount)
                FROM `tabSales Invoice`
                WHERE customer = %s AND docstatus = 1
            )
            WHERE name = %s
        """, (self.customer, self.customer))

    def send_invoice_email(self):
        """Send the invoice PDF to the customer via email."""
        if not self.customer_email:
            return

        frappe.sendmail(
            recipients=[self.customer_email],
            subject=f"Invoice {self.name} — {self.company}",
            message=f"""
                Dear {self.customer_name},

                Please find attached your invoice {self.name}
                for {self.currency} {self.grand_total}.

                Due Date: {self.due_date}

                Thank you for your business.
            """,
            attachments=[
                frappe.attach_print(
                    self.doctype, self.name, print_format="Standard"
                )
            ]
        )

    def on_cancel(self):
        """Reverse GL entries and update outstanding on cancellation."""
        from erpnext.accounts.general_ledger import make_gl_entries
        make_gl_entries(
            self.get_gl_entries(), cancel=True, adv_adj=False
        )
        self.update_customer_outstanding()


def get_invoice_summary(customer, from_date=None, to_date=None):
    """
    Whitelisted API to get invoice summary for a customer.

    Args:
        customer: Customer ID
        from_date: Start date filter (optional)
        to_date: End date filter (optional)

    Returns:
        dict with total_invoices, total_amount, outstanding_amount
    """
    filters = {"customer": customer, "docstatus": 1}

    if from_date:
        filters["posting_date"] = [">=", from_date]
    if to_date:
        filters.setdefault("posting_date", [])
        if isinstance(filters["posting_date"], list):
            filters["posting_date"] = [
                "between", [from_date or "2000-01-01", to_date]
            ]

    invoices = frappe.get_all(
        "Sales Invoice",
        filters=filters,
        fields=["name", "grand_total", "outstanding_amount", "posting_date"]
    )

    return {
        "total_invoices": len(invoices),
        "total_amount": sum(flt(inv.grand_total) for inv in invoices),
        "outstanding_amount": sum(
            flt(inv.outstanding_amount) for inv in invoices
        ),
        "invoices": invoices
    }
