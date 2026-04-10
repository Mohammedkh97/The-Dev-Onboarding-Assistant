/**
 * Onboarding Form — Client-side controller for the Employee Onboarding DocType.
 *
 * Handles form setup, field visibility, dynamic filters,
 * and interactive onboarding checklist logic.
 */

frappe.ui.form.on("Employee Onboarding", {
    /**
     * Called once when the form is first loaded.
     * Sets up initial configuration and event handlers.
     */
    setup(frm) {
        // Set query filters for the department field
        frm.set_query("department", function () {
            return {
                filters: {
                    company: frm.doc.company,
                    is_active: 1,
                },
            };
        });

        // Set query filters for the designation field
        frm.set_query("designation", function () {
            return {
                filters: {
                    department: frm.doc.department,
                },
            };
        });

        // Filter onboarding template by company and department
        frm.set_query("onboarding_template", function () {
            return {
                filters: {
                    company: frm.doc.company,
                    department: frm.doc.department || undefined,
                },
            };
        });
    },

    /**
     * Called every time the form is refreshed/rendered.
     * Controls field visibility and adds custom buttons.
     */
    refresh(frm) {
        // Show progress indicator
        if (frm.doc.docstatus === 1) {
            const completed = frm.doc.activities.filter(
                (a) => a.status === "Completed"
            ).length;
            const total = frm.doc.activities.length;
            const percent = total > 0 ? Math.round((completed / total) * 100) : 0;

            frm.dashboard.add_progress("Onboarding Progress", percent);
            frm.dashboard.add_comment(
                `${completed} of ${total} activities completed (${percent}%)`
            );
        }

        // Add custom buttons for submitted documents
        if (frm.doc.docstatus === 1 && frm.doc.boarding_status !== "Completed") {
            frm.add_custom_button(
                __("Mark Complete"),
                function () {
                    frm.call("mark_onboarding_complete").then(() => {
                        frm.reload_doc();
                        frappe.show_alert({
                            message: __("Onboarding marked as complete!"),
                            indicator: "green",
                        });
                    });
                },
                __("Actions")
            );

            frm.add_custom_button(
                __("Send Welcome Email"),
                function () {
                    frm.call("send_welcome_email").then(() => {
                        frappe.show_alert({
                            message: __("Welcome email sent successfully"),
                            indicator: "blue",
                        });
                    });
                },
                __("Actions")
            );
        }

        // Toggle field visibility based on status
        frm.toggle_display("boarding_status", frm.doc.docstatus === 1);
        frm.toggle_display("completed_on", frm.doc.boarding_status === "Completed");
    },

    /**
     * When company changes, clear dependent fields.
     */
    company(frm) {
        frm.set_value("department", "");
        frm.set_value("designation", "");
        frm.set_value("onboarding_template", "");
    },

    /**
     * When department changes, clear designation and reload template options.
     */
    department(frm) {
        frm.set_value("designation", "");
        frm.set_value("onboarding_template", "");
    },

    /**
     * When an onboarding template is selected, fetch and populate activities.
     */
    onboarding_template(frm) {
        if (!frm.doc.onboarding_template) return;

        frappe.call({
            method: "frappe.client.get",
            args: {
                doctype: "Onboarding Template",
                name: frm.doc.onboarding_template,
            },
            callback(r) {
                if (!r.message) return;

                const template = r.message;

                // Clear existing activities
                frm.clear_table("activities");

                // Populate from template
                template.activities.forEach((activity) => {
                    const row = frm.add_child("activities");
                    row.activity_name = activity.activity_name;
                    row.description = activity.description;
                    row.responsible_user = activity.responsible_user;
                    row.duration_days = activity.duration_days;
                    row.status = "Pending";
                });

                frm.refresh_field("activities");

                frappe.show_alert({
                    message: __(
                        `Loaded ${template.activities.length} activities from template`
                    ),
                    indicator: "blue",
                });
            },
        });
    },
});

/**
 * Child table event handlers for the Activities table.
 */
frappe.ui.form.on("Onboarding Activity", {
    /**
     * When an activity's status is changed, update the progress bar.
     */
    status(frm, cdt, cdn) {
        const row = locals[cdt][cdn];

        // Auto-set completed date
        if (row.status === "Completed" && !row.completed_on) {
            frappe.model.set_value(cdt, cdn, "completed_on", frappe.datetime.now_date());
        }

        // Recalculate progress
        updateProgress(frm);
    },

    /**
     * When a row is removed, recalculate progress.
     */
    activities_remove(frm) {
        updateProgress(frm);
    },
});

/**
 * Updates the onboarding progress percentage on the form.
 *
 * @param {Object} frm - The current Frappe form object
 */
function updateProgress(frm) {
    const activities = frm.doc.activities || [];
    const completed = activities.filter((a) => a.status === "Completed").length;
    const total = activities.length;

    if (total === 0) return;

    const percent = Math.round((completed / total) * 100);

    frm.dashboard.add_progress("Onboarding Progress", percent);

    // Auto-mark as complete if all activities are done
    if (completed === total && frm.doc.boarding_status !== "Completed") {
        frappe.confirm(
            __("All activities are complete. Mark onboarding as finished?"),
            function () {
                frm.call("mark_onboarding_complete").then(() => {
                    frm.reload_doc();
                });
            }
        );
    }
}
