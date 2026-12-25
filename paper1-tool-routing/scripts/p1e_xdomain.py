"""Paper 1 / P1-E5: cross-domain routing set (synthetic, authored for this project; no third-party text, no enterprise data).

  python paper1-tool-routing/scripts/p1e_xdomain.py
Writes (gitignored) data/processed/paper1/bench_e/xdomain_{dev,confirm}.jsonl and adds an `xdomain` entry to
data/manifests/derived/paper1e_bench.json.

Six operational domains with 8 tools each, deliberately including near-duplicate functions inside a domain (CPU vs
memory metrics; acknowledge vs silence alerts; search vs similar documents; create vs reschedule events ...). Every
tool has five requests written by one author: two with high lexical overlap with the tool's description and three
paraphrases with low overlap. NO_CALL requests are in-domain operations no listed tool performs (or general requests);
each was checked by the author against all eight domain tools, and requests whose answer was arguable were removed
before freezing. Candidate set: the 8 domain tools + 2 random public-registry tools, fresh random Tool IDs, shuffled.
Split by DOMAIN: calendar and inventory are xdomain-dev (pipeline sanity checks only; no threshold is ever fitted on
any xdomain item); cloud monitoring, document retrieval, customer support and data analytics are xdomain-confirm.
Novelty is measured against the public registry: a tool has `novel_function` if no registry tool has its normalised
name or a description token-Jaccard >= 0.3 with it.
Limitation: one author, one phrasing style; synthetic requests are cleaner than real traffic.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper1-tool-routing"))
sys.path.insert(0, str(ROOT / "paper1-tool-routing/scripts"))
import p1b_build as PB  # noqa: E402
from routing.core import norm_name, tokens  # noqa: E402

OUT = ROOT / "data/processed/paper1/bench_e"
SEED = 31001
D = {}
D["cloud_monitoring"] = ("confirm", [
    ("get_cpu_utilization", "Return CPU utilization time series for a compute instance over a time window.", [
        "What was the CPU utilization on instance web-07 over the last hour?", "Show me CPU load for db-primary since this morning.",
        "Is the api-3 box maxing out its processor right now?", "How hard has the processor on worker-12 been working over the past day?",
        "Are the cores on cache-2 pegged during the nightly batch?"]),
    ("get_memory_usage", "Return memory usage metrics for a compute instance over a time window.", [
        "Show memory usage for db-primary over the last 6 hours.", "How much memory is instance web-07 using?",
        "Is the search node running out of RAM?", "Check whether worker-12 has been leaking RAM since yesterday's deploy.",
        "How close is analytics-1 to exhausting its heap and RAM right now?"]),
    ("list_active_alerts", "List currently firing monitoring alerts, optionally filtered by severity or service.", [
        "List all critical active alerts for the payments service.", "Which monitoring alerts are currently firing?",
        "Is anything paging right now?", "What's on fire in production at the moment?", "Show me open warnings for the checkout service."]),
    ("acknowledge_alert", "Acknowledge a firing alert so that on-call notifications stop escalating.", [
        "Acknowledge alert ALR-2291.", "I'm looking into the disk alert on db-primary, acknowledge it so notifications stop escalating.",
        "I've got incident page 5512, tell the pager I'm on it.", "Mark the latency alarm as being handled by me.",
        "Let on-call know I've picked up the high-error-rate page."]),
    ("create_alert_rule", "Create a new alert rule that fires when a metric crosses a threshold.", [
        "Create an alert rule that fires when p95 latency crosses 800 ms.", "Add a new alert rule for disk usage over the 90% threshold on db hosts.",
        "Notify us whenever error rate on checkout goes above 2%.", "I want to be warned if queue depth stays above 10k for five minutes.",
        "Page the team when the login success ratio drops under 95 percent."]),
    ("query_service_logs", "Search application log lines for a service within a time range using a text query.", [
        "Search the auth-service logs for 'token expired' in the last hour.", "Find log lines mentioning NullPointerException in the billing service today.",
        "What did the gateway print around the time of the 503s this morning?", "Pull up any stack traces the payments service emitted overnight.",
        "Did checkout write anything about timeouts after 2 pm?"]),
    ("get_service_uptime", "Report availability (uptime percentage) of a service over a reporting period.", [
        "What was the uptime percentage of the payments API last month?", "Report the availability of the login service this quarter.",
        "Did we meet our 99.9% target for search in November?", "How reliable has the checkout service been over the past 30 days?",
        "What SLA attainment did the public API reach in Q3?"]),
    ("silence_alerts", "Mute notifications for alerts matching a label selector for a fixed duration (maintenance window).", [
        "Silence all alerts for the db cluster for the next two hours, maintenance window.", "Mute notifications for alerts labelled team=storage until tomorrow morning.",
        "We're upgrading the gateway tonight, keep it quiet for 3 hours.", "Don't page anyone about the batch workers while the migration runs this afternoon.",
        "Put the cache servers on hold from paging for 45 minutes while we patch them."])],
    ["Restart the web-07 instance.", "Scale the checkout deployment to 10 replicas.", "Roll back yesterday's release of the billing service.",
     "Rotate the TLS certificate on the load balancer.", "Delete the alert rule named high-cpu-old.", "Write a postmortem template for an outage.",
     "Open a firewall port 8443 on the api hosts.", "Increase the disk size of db-primary to 2 TB.",
     "Tell me a joke about servers.", "Translate 'monitoring dashboard' into French."])
D["calendar"] = ("dev", [
    ("create_event", "Create a calendar event with a title, start time, duration and optional attendees.", [
        "Create an event called 'Budget review' tomorrow at 10am for one hour.", "Add a calendar event for lunch with Priya next Tuesday at noon.",
        "Put a dentist appointment down for Friday at 3 pm.", "Block 2 to 4 pm on Thursday for deep work.", "Get Marco and Lee into a kickoff with me on Monday at 9."]),
    ("find_free_slots", "Find time slots when all listed people are free within a date range.", [
        "Find free slots when Ana, Ben and I are all free next week.", "Find a 30-minute free time slot for the whole design team on Wednesday.",
        "Is there a moment on Friday when both Sam and Julia are available?", "What's the earliest opening shared by me and the hiring manager this week?",
        "Suggest a common gap in our calendars for a 1-hour sync."]),
    ("list_events", "List calendar events for a given day or date range.", [
        "List my calendar events for next Monday.", "What events are on my calendar tomorrow?", "Do I have anything on the 14th?",
        "How busy am I this afternoon?", "Walk me through my agenda for the rest of the week."]),
    ("cancel_event", "Cancel an existing calendar event and notify its attendees.", [
        "Cancel the 'Budget review' event and notify attendees.", "Cancel tomorrow's standup event.", "Call off the offsite planning session on Thursday.",
        "Scrap Friday's dentist appointment, I'm not going.", "The vendor demo isn't happening anymore, drop it and let people know."]),
    ("reschedule_event", "Move an existing event to a new start time.", [
        "Reschedule the budget review event to start at 2 pm.", "Move my 1:1 event with Ken to a new start time tomorrow.",
        "Push Thursday's kickoff to next Monday, same hour.", "Can the design critique happen an hour later instead?", "Bump the retro from 4 to 5 pm."]),
    ("set_out_of_office", "Set an out-of-office period with an automatic reply message.", [
        "Set me out of office from December 27 to January 3.", "Turn on an out-of-office automatic reply saying I'm on vacation until Monday.",
        "I'm on parental leave next month, let people know automatically when they email.", "Mark me away during the conference next week with a note to contact Dana.",
        "I'm sick tomorrow, make sure anyone writing to me hears that."]),
    ("get_timezone_offset", "Return the current UTC offset and local time for a city or time zone.", [
        "What's the current UTC offset for Sydney?", "What is the local time in Tokyo right now?", "How many hours ahead of London is Singapore?",
        "Is it a reasonable hour to phone someone in Mumbai now?", "If I ping my colleague in Denver at this moment, will they be awake?"]),
    ("book_meeting_room", "Reserve a physical meeting room for a time slot.", [
        "Book a meeting room for 6 people at 3pm today.", "Reserve the Everest meeting room Thursday 10 to 11.",
        "I need a space with a projector for the training session on Friday morning.", "Grab a quiet huddle space for my interview at 2.",
        "Secure somewhere in the office where eight of us can sit together after lunch."])],
    ["Send a thank-you email to the interview panel.", "Order catering for the Friday offsite.", "Which public holidays are there in Germany next year?",
     "Summarize the notes from yesterday's planning meeting.", "Share my calendar with my new assistant.", "Sync my calendar with my phone.",
     "Book a flight to Boston for the conference.", "What's a good way to run a productive meeting?", "Write a haiku about Mondays.",
     "Convert 72 degrees Fahrenheit to Celsius."])
D["document_retrieval"] = ("confirm", [
    ("search_documents", "Full-text search across the company document store; returns matching document titles and snippets.", [
        "Search the document store for the travel reimbursement policy.", "Search documents that mention the Falcon project.",
        "Where is the onboarding checklist for new engineers?", "Is there something written up about our data retention rules?",
        "Look for anything we have on GDPR consent handling."]),
    ("get_document", "Fetch the full content of a document by its document ID.", [
        "Fetch the full content of document DOC-4471.", "Get the document with ID KB-102.", "Show me everything in doc 8832.",
        "I need the complete body of DOC-9001, not a summary.", "Load DOC-310 so I can read it."]),
    ("summarize_document", "Produce a short summary of a document given its ID.", [
        "Summarize document DOC-4471.", "Give me a short summary of doc 8832.", "TL;DR of KB-102 please.",
        "What are the main takeaways from DOC-9001?", "Boil the quarterly report DOC-552 down to its key points."]),
    ("list_recent_documents", "List documents the user opened or edited recently.", [
        "List the documents I edited recently.", "Show my recently opened documents.", "Which docs was I looking at yesterday?",
        "Bring up the stuff I had open last session.", "What have I touched in the last few days?"]),
    ("share_document", "Share a document with another user and set their permission level.", [
        "Share DOC-4471 with maria@example.com with editor permission.", "Share the roadmap document with Tom, view-only permission.",
        "Let the legal team comment on contract DOC-77.", "Make the design spec available to Kenji so he can make changes.",
        "Grant read-only rights on KB-102 to the support group."]),
    ("get_document_versions", "List the revision history of a document, with authors and timestamps.", [
        "Show the revision history of document DOC-4471.", "List the versions of KB-102 with authors and timestamps.",
        "Who changed the pricing doc last and when?", "When was the security policy last edited, and by whom?", "Trace how DOC-9001 evolved over time."]),
    ("find_similar_documents", "Return documents semantically similar to a given document.", [
        "Find documents similar to DOC-4471.", "Return documents semantically similar to the Falcon design proposal DOC-120.",
        "What else reads like KB-102?", "Recommend related material to the onboarding guide DOC-33.", "Show me write-ups that resemble DOC-9001 in content."]),
    ("extract_tables", "Extract tables from a document as structured rows and columns.", [
        "Extract the tables from DOC-552.", "Extract the budget table in the Q3 report as structured rows and columns.",
        "Get the spreadsheet-style data out of KB-102.", "Turn the grid in DOC-9001 into data I can sort.",
        "Give me the numbers from the pricing matrix in DOC-77 in tabular form."])],
    ["Delete DOC-4471 permanently.", "Print DOC-552 on the third-floor printer.", "Rename the roadmap document to 'Roadmap 2027'.",
     "Create a new blank document called meeting notes.", "Restore the deleted folder from last week's backup.",
     "What's the difference between a wiki and a document store?", "Schedule a review meeting for the design spec.",
     "Spell-check this sentence: 'recieve the documnet'.", "Tell me a fun fact about libraries.", "What's 15% of 240?"])
D["inventory"] = ("dev", [
    ("get_stock_level", "Return on-hand quantity of a product (SKU) at a warehouse.", [
        "What is the on-hand quantity of SKU A-1001 at the Dallas warehouse?", "Check the stock level of SKU 55-RED at the Reno warehouse.",
        "Do we still have any of the blue kettles in Newark?", "Is the 4K monitor sitting on shelves in Atlanta?", "How many X200 parts are left in the main depot?"]),
    ("reserve_stock", "Reserve a quantity of a SKU for an order so it cannot be sold elsewhere.", [
        "Reserve 20 units of A-1001 for order 7781.", "Reserve stock for order 120-B: 3 units of the monitor SKU.",
        "Hold 5 blue kettles for the Smith purchase so nobody else sells them.", "Earmark 50 boxes of screws for the hospital contract.",
        "Lock in 12 X200 parts against sales order SO-55."]),
    ("create_purchase_order", "Create a purchase order to a supplier to replenish a SKU.", [
        "Create a purchase order for 500 units of A-1001 from Acme Supply.", "Create a purchase order to replenish the monitor SKU with 40 units.",
        "Get more blue kettles from our supplier, 200 should do.", "Buy another pallet of packing tape from the usual vendor.",
        "Restock X200 by ordering 1,000 pieces from Delta Parts."]),
    ("transfer_stock", "Move quantity of a SKU from one warehouse to another.", [
        "Transfer 30 units of A-1001 from the Dallas warehouse to Reno.", "Move stock of SKU X200 from the main warehouse to the overflow warehouse: 200 units.",
        "Send 10 kettles from Newark over to the Boston site.", "Rebalance by relocating 15 monitors from Atlanta to Miami.",
        "Ship 100 boxes of our screws from the east building to the west building."]),
    ("list_low_stock_items", "List SKUs whose on-hand quantity is below their reorder point.", [
        "List the SKUs below their reorder point.", "Which items are low stock right now?", "What are we about to run out of?",
        "Show me products that need restocking soon.", "Flag anything that has dropped under its safety level."]),
    ("record_stock_adjustment", "Record an inventory adjustment (damage, loss, recount) for a SKU.", [
        "Record a stock adjustment: 4 units of A-1001 damaged in Dallas.", "Record an inventory adjustment after the recount of X200: 7 extra.",
        "Write off 2 kettles that went missing in Newark.", "A forklift broke three monitors this morning, note it.",
        "Log shrinkage of 12 boxes of screws at the main depot."]),
    ("get_supplier_lead_time", "Return the typical delivery lead time of a supplier for a SKU.", [
        "What is the supplier lead time for A-1001 from Acme Supply?", "Get the typical delivery lead time of Delta Parts for X200.",
        "If I order kettles today, when would they show up?", "How many days does our tape vendor usually need?",
        "Expected turnaround from the monitor manufacturer?"]),
    ("lookup_product", "Look up product details (name, dimensions, price) by SKU or barcode.", [
        "Look up the product details for SKU A-1001.", "Look up the product with barcode 0123456789012.",
        "What are the dimensions of item 55-RED?", "How much does one X200 part cost?", "Tell me the name and weight of B-77."])],
    ["Fire the night-shift warehouse supervisor.", "What's the best way to organize shelves for fast picking?",
     "Design a barcode label for a new product.", "Forecast next quarter's demand for kettles.", "Cancel purchase order PO-889.",
     "Calculate the volume of a 30x20x10 cm box.", "Track the FedEx shipment 7781-XYZ.", "Set the price of A-1001 to $19.99.",
     "What's the capital of Peru?", "Write a limerick about forklifts."])
D["customer_support"] = ("confirm", [
    ("create_ticket", "Open a new support ticket for a customer issue.", [
        "Open a new support ticket: customer 4412 says the app crashes on login.", "Create a ticket for Jane Doe's issue, her package arrived damaged.",
        "Start a case for the customer who can't reset their password.", "Record this complaint about the billing error so the team can follow up.",
        "File something for account 9921 so someone looks at their problem."]),
    ("get_ticket_status", "Return the current status and assignee of a support ticket.", [
        "What is the status of support ticket T-5531?", "Get the current status and assignee of ticket 8812.",
        "Has anyone picked up T-100 yet?", "Is the damaged-package case for Jane resolved?", "Where are we on request 4410?"]),
    ("escalate_ticket", "Escalate a support ticket to a higher support tier or manager.", [
        "Escalate ticket T-5531 to tier 2.", "Escalate support ticket 8812 to a manager.", "Send T-100 to the senior team.",
        "The customer is furious, raise 4410 to the next level.", "Get engineering involved on case 3002."]),
    ("issue_refund", "Issue a refund for an order to the customer's original payment method.", [
        "Issue a refund for order 70012.", "Refund order 3391 to the original payment method.", "Give the customer their money back for 5520.",
        "Reverse the charge for the cancelled subscription, order 881.", "They returned the shoes from 6610, reimburse them."]),
    ("lookup_order", "Retrieve order details (items, shipping status, total) by order number.", [
        "Look up the details of order 70012.", "Retrieve the shipping status of order 5520.", "What items were in 3391?",
        "How much did the customer pay for 881?", "Has 6610 left the warehouse yet?"]),
    ("search_help_articles", "Search the help-center knowledge base for articles answering a question.", [
        "Search help articles about resetting a password.", "Search the help-center knowledge base for changing a shipping address.",
        "What does our documentation say about return windows?", "Do we have a guide explaining two-factor setup for customers?",
        "Point me to self-service instructions for cancelling a subscription."]),
    ("update_customer_email", "Change the email address on a customer account.", [
        "Change the email address on account 4412 to new@example.com.", "Update the customer email for Jane Doe to jane.d@example.org.",
        "Customer 9921 wants notifications to go to a different inbox: sam@work.com.", "Replace the old contact on account 3002 with lee@example.net.",
        "Switch user 770's login to the address they gave us on the call."]),
    ("send_customer_survey", "Send a satisfaction survey to a customer after an interaction.", [
        "Send a satisfaction survey to the customer on ticket T-5531.", "Send the customer survey to account 9921.",
        "Ask Jane Doe how we did after closing her case.", "Collect feedback from the customer we just helped.",
        "Get a rating from customer 4412 about today's call."])],
    ["Delete customer account 4412 permanently.", "What's a polite way to apologize for a delay?", "Transfer this call to the phone queue.",
     "Change the shipping address on order 5520.", "Give the customer a 20% discount code.", "Translate the customer's message from German.",
     "Merge customer accounts 4412 and 4413.", "Block this customer's phone number.", "Tell me a joke about customer service.", "What's 12 times 17?"])
D["data_analytics"] = ("confirm", [
    ("run_sql_query", "Run a read-only SQL query against the analytics warehouse and return rows.", [
        "Run this SQL query: SELECT count(*) FROM orders WHERE region='EU'.", "Run a SQL query against the warehouse for the top 10 customers by revenue in 2026.",
        "How many signups per day did we have last week? Pull it from the events table.", "Get me the raw rows of refunds over $500 from payments.",
        "Join users and orders to find people who bought twice in a month."]),
    ("get_metric_summary", "Return a summary (total, average, change vs previous period) for a named business metric.", [
        "Give me a metric summary for weekly active users.", "Summarize the revenue metric with change vs previous period.",
        "How is our conversion rate trending versus last quarter?", "What's the average order value this week?", "How bad was churn in Q3?"]),
    ("create_chart", "Create a chart (line, bar, pie) from a saved query result.", [
        "Create a line chart from my saved query of daily signups.", "Create a bar chart of the revenue-by-region saved query result.",
        "Visualize the device split as a pie.", "Turn saved query Q-77 into a graph.", "I want to see weekly sales drawn out over time."]),
    ("list_datasets", "List the datasets and tables available in the analytics warehouse.", [
        "List the datasets available in the analytics warehouse.", "List the tables available in the warehouse.",
        "Which data sources do we have for marketing?", "Show me everything in the catalog.", "Is there anything with web traffic data somewhere?"]),
    ("describe_table", "Return the column names and types of a warehouse table.", [
        "Describe the table events.page_views: column names and types.", "What columns does the orders table have?",
        "What's the data type of created_at in users?", "Which fields are in subscriptions?", "Before I write my query, what does payments look like?"]),
    ("schedule_report", "Schedule a recurring email delivery of a dashboard or report.", [
        "Schedule a recurring email of the sales dashboard every Monday at 8am.", "Schedule the KPI report for daily email delivery.",
        "Set up a monthly delivery of the churn numbers to finance.", "I'd like the marketing dashboard in my inbox every week.",
        "Automate sending the ops summary to the on-call channel each Friday."]),
    ("detect_anomalies", "Detect unusual spikes or drops in a metric's time series.", [
        "Detect anomalies in daily revenue for the last 90 days.", "Detect unusual spikes in checkout errors this week.",
        "Did anything weird happen with signups recently?", "Flag abnormal drops in traffic over the holiday period.",
        "Was last Tuesday's order volume an outlier?"]),
    ("export_to_csv", "Export a query result or table to a downloadable CSV file.", [
        "Export the top customers query result to CSV.", "Export the orders table to a downloadable CSV file.",
        "Give me a spreadsheet file of last month's refunds result.", "I need the signup numbers in something I can open in Excel.",
        "Save the output so I can share it as comma-separated values."])],
    ["Drop the staging_orders table.", "Explain the difference between median and mean.", "Build a machine learning model to predict churn.",
     "Grant Alice access to the finance dataset.", "Rename the column cust_id to customer_id.", "Write a Python function that reverses a string.",
     "What's a good color palette for dashboards?", "Insert a new row into the products table.", "Who won the 2018 World Cup?",
     "Recommend a book about statistics."])


def main() -> int:
    reg = [json.loads(l) for l in open(ROOT / "data/processed/paper1/registry.jsonl")]
    reg = [t for t in reg if PB.tool_group(t["name"]) != "paper2"]
    reg_names = {norm_name(t["name"]) for t in reg}
    reg_desc = [set(tokens(t["description"])) for t in reg]
    B = PB.Builder()
    bench = {"dev": [], "confirm": []}
    novelty = {}
    for dom, (split, tools, ncs) in D.items():
        assert len(tools) == 8 and all(len(r) == 5 for _, _, r in tools) and len(ncs) == 10, dom
        for name, desc, _ in tools:
            dt = set(tokens(desc))
            mj = max(len(dt & x) / len(dt | x) for x in reg_desc if x)
            novelty[name] = {"name_in_registry": norm_name(name) in reg_names, "max_desc_jaccard": round(mj, 3),
                             "novel_function": norm_name(name) not in reg_names and mj < 0.3}
        dtools = [{"name": n, "description": d} for n, d, _ in tools]
        items = [(r, t, i) for t, (_, _, rs) in zip(dtools, tools) for i, r in enumerate(rs)] + [(r, None, None) for r in ncs]
        for j, (req, g, i) in enumerate(items):
            irng = random.Random(f"{SEED}:{dom}:{j}")
            extra = B.random_fill(req, 2, None, dtools, rng=irng)
            pid = "x" + hashlib.sha256(f"{dom}:{req}".encode()).hexdigest()[:8]
            base = {"id": f"x{split}.{dom}.{pid}", "request": req, "track": "xdomain", "split": f"x_{split}", "provisional": False,
                    "domain": dom, "provenance": {"source": "synthetic_xdomain", "source_id": pid, "pid": pid,
                                                  "nocall_kind": None if g else "authored_no_tool", "used_in_project_sft": False,
                                                  "phrasing": None if g is None else ("lexical" if i < 2 else "paraphrase"),
                                                  "gold_novel_function": None if g is None else novelty[g["name"]]["novel_function"]}}
            bench[split].append(B.finalize(base, dtools + extra, g, irng))
    OUT.mkdir(parents=True, exist_ok=True)
    mp = ROOT / "data/manifests/derived/paper1e_bench.json"
    man = json.loads(mp.read_text())
    man["xdomain"] = {"seed": SEED, "domains": {d: v[0] for d, v in D.items()}, "tool_novelty": novelty, "files": {}}
    for split, rows in bench.items():
        p = OUT / f"xdomain_{split}.jsonl"
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        man["xdomain"]["files"][split] = {"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                          "n": len(rows), "n_no_call": sum(r["label"] == "no_call" for r in rows)}
    mp.write_text(json.dumps(man, indent=2) + "\n")
    print(json.dumps(man["xdomain"]["files"]), sum(v["novel_function"] for v in novelty.values()), "novel of", len(novelty))
    return 0


if __name__ == "__main__":
    sys.exit(main())
