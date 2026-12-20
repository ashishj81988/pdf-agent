#!/usr/bin/env python3
"""Create a longer made-up PDF for testing search: a 37-page warehouse manual. Safe to re-run.

Every clause is one page. The pages are deliberately alike (same layout, similar words,
many numbers and codes), which is what makes search hard in real manuals: a question
about "the cold room" has to find one page among several that mention temperature.
Everything here is invented. Needs reportlab.
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

HERE = Path(__file__).resolve().parent

# (clause code, title, sentences). Page number = position in this list + 2 (page 1 is the cover).
CLAUSES = [
    ("WH-1.1", "Site hours", ["The Talegaon site receives goods from 06:00 to 22:00 on weekdays and from 08:00 to 14:00 on Saturdays.", "No truck is unloaded on Sundays or on the eleven listed public holidays.", "The night security shift runs from 22:00 to 06:00 with three guards."]),
    ("WH-1.2", "Visitor entry", ["Every visitor signs in at Gate 2 and wears a yellow badge.", "A visitor is escorted at all times and may not enter Zone C.", "Badges are returned at the gate; a lost badge costs the host department Rs 500."]),
    ("WH-2.1", "Receiving a delivery", ["A delivery is checked against its purchase order before the driver leaves.", "The receiving clerk counts cartons, not pallets, and writes the count on form GRN-4.", "A shortage of more than 2 percent is reported to the buyer within four hours."]),
    ("WH-2.2", "Damaged goods on arrival", ["Cartons that arrive crushed or wet are photographed and moved to the quarantine cage.", "The carrier is told in writing within 24 hours.", "Damaged stock is never put on a picking shelf, even if the contents look fine."]),
    ("WH-2.3", "Supplier returns", ["Goods rejected at receiving are sent back within seven working days.", "Each return carries a debit note numbered in the DN-2026 series.", "The supplier pays the return freight when the fault is theirs."]),
    ("WH-3.1", "Putaway", ["Received stock is put away within eight working hours.", "Heavy items, above 25 kg a carton, go on the two lowest shelf levels.", "The putaway location is scanned twice: once on the shelf label and once on the carton."]),
    ("WH-3.2", "Shelf labelling", ["A location code has four parts: zone, aisle, bay and level, for example B-07-12-3.", "Labels are printed in black on white; red labels mark a blocked location.", "A torn label is replaced the same day."]),
    ("WH-3.3", "Fast-moving items", ["The 200 fastest-moving items are kept in Zone A, nearest to the packing tables.", "The list is recalculated on the first Monday of each month.", "An item that drops out of the list is moved within two weeks."]),
    ("WH-4.1", "Cold room", ["The cold room is kept between 2 and 8 degrees Celsius.", "The temperature is logged every 30 minutes by sensor TL-88 and checked by a person twice a shift.", "If the reading stays above 8 degrees for more than 45 minutes, the stock is moved to the backup chiller."]),
    ("WH-4.2", "Frozen storage", ["Frozen goods are held at minus 18 degrees Celsius or colder.", "The freezer door may stay open for at most 90 seconds at a time.", "Staff work in the freezer for no longer than 20 minutes without a warm break."]),
    ("WH-4.3", "Temperature alarm", ["A temperature alarm sounds in the control room and sends a message to the shift lead's phone.", "The shift lead acknowledges it within ten minutes.", "Three alarms from the same unit in one week mean the unit is serviced before it is used again."]),
    ("WH-5.1", "Hazardous materials", ["Flammable liquids are stored only in Zone C, in the fire-rated cabinets.", "No more than 400 litres are kept on site at one time.", "The safety data sheet for each product hangs on the cabinet door."]),
    ("WH-5.2", "Battery storage", ["Lithium batteries are stored at 30 to 50 percent charge, away from direct sunlight.", "A swollen or leaking battery is placed in the sand bin outside Dock 4.", "Battery pallets are never stacked more than two high."]),
    ("WH-5.3", "Spill response", ["A spill smaller than five litres is cleaned by the nearest trained employee with the yellow spill kit.", "A larger spill closes the aisle and the safety officer is called on extension 3120.", "Used absorbent is treated as hazardous waste."]),
    ("WH-6.1", "Picking", ["Orders are picked in waves released every 45 minutes.", "A picker scans the location, then the item, then the tote.", "A pick that cannot be found is marked short and checked by a supervisor within the hour."]),
    ("WH-6.2", "Picking accuracy", ["The target is no more than three wrong picks in every thousand lines.", "Each picker's error rate is posted weekly on the team board.", "A picker above the target for two weeks in a row is retrained."]),
    ("WH-6.3", "High-value items", ["Items worth more than Rs 20,000 each are kept in the locked cage in Zone D.", "They are picked by two people together and the cage log is signed by both.", "The cage is counted in full every Friday."]),
    ("WH-7.1", "Packing", ["Every parcel is weighed after sealing and the weight is compared with the expected weight.", "A difference of more than 5 percent sends the parcel back for a recheck.", "Fragile items get two layers of bubble wrap and a red FRAGILE sticker."]),
    ("WH-7.2", "Packing materials", ["Cartons are bought in six sizes, coded K1 to K6.", "The system proposes the smallest carton that fits; the packer may go one size up but not two.", "Plastic filler is not used; only paper."]),
    ("WH-7.3", "Shipping labels", ["A shipping label shows the order number, the carrier code and the route code.", "Labels are printed only after the parcel passes the weight check.", "A reprinted label cancels the earlier one automatically."]),
    ("WH-8.1", "Dispatch cut-off", ["Orders confirmed before 15:30 leave the same day.", "The last carrier collection is at 18:45 from Dock 6.", "Orders confirmed later are dispatched on the next working day."]),
    ("WH-8.2", "Carrier handover", ["The driver signs the manifest for the number of parcels, not for their contents.", "Parcels are loaded heaviest first.", "A parcel left behind is reported to customer service before 20:00."]),
    ("WH-8.3", "Export shipments", ["Export parcels need a commercial invoice in three copies and the HS code of every item.", "The export desk checks the documents before the parcel is sealed.", "Shipments to a new country are approved by the compliance manager."]),
    ("WH-9.1", "Customer returns", ["A returned parcel is opened and graded within two working days of arrival.", "Grade A stock goes back on the shelf, grade B is sold as open-box and grade C is scrapped.", "The refund is released when grading is recorded."]),
    ("WH-9.2", "Return fraud checks", ["A return whose weight differs from the shipped weight by more than 10 percent is held for review.", "The serial number is compared with the one sent out.", "Three held returns from one customer in a year are reported to the fraud team."]),
    ("WH-10.1", "Cycle counting", ["Every location is counted at least four times a year.", "Zone A locations are counted monthly.", "A count that differs from the system by more than 1 percent is recounted by a second person."]),
    ("WH-10.2", "Annual stocktake", ["The full stocktake takes place in the last week of March.", "Receiving and dispatch stop for two days during the count.", "External auditors observe the count of the locked cage."]),
    ("WH-10.3", "Stock adjustments", ["An adjustment below Rs 5,000 is approved by the shift lead.", "Between Rs 5,000 and Rs 50,000 it needs the warehouse manager.", "Anything above Rs 50,000 goes to the finance controller."]),
    ("WH-11.1", "Forklift rules", ["Only licensed operators drive a forklift, and the licence is renewed every three years.", "The speed limit inside the building is 8 km per hour.", "The horn is sounded at every aisle end and doorway."]),
    ("WH-11.2", "Forklift charging", ["Electric forklifts are charged in the charging bay beside Dock 1, never in an aisle.", "A truck is put on charge when its battery falls to 20 percent.", "The daily check sheet is filled in before the first use of each shift."]),
    ("WH-11.3", "Pedestrian safety", ["Pedestrians keep to the green walkways and wear a high-visibility vest.", "Mobile phones are not used while walking in a forklift area.", "Visitors and new staff get a ten-minute safety briefing before entering the floor."]),
    ("WH-12.1", "Fire safety", ["Fire drills are held twice a year, in April and October.", "The assembly point is the north car park.", "Extinguishers are inspected monthly and the sprinkler system every six months."]),
    ("WH-12.2", "First aid", ["Each shift has at least two trained first-aiders, named on the notice board.", "First-aid boxes are at Dock 1, Dock 6 and the canteen.", "Every injury, however small, is entered in the accident book the same day."]),
    ("WH-12.3", "Working at height", ["Work above two metres needs a harness and a second person on the ground.", "Ladders are checked before use and tagged green or red.", "Nobody climbs the racking; a platform truck is used."]),
    ("WH-13.1", "Shift handover", ["The outgoing shift lead writes the handover note 15 minutes before the shift ends.", "It lists open orders, equipment faults and any quarantine stock.", "The incoming lead signs it before taking over."]),
    ("WH-13.2", "Overtime", ["Overtime is approved in advance by the warehouse manager.", "It is paid at one and a half times the normal rate, and at double rate on a public holiday.", "No employee works more than 12 hours in a day."]),
]


def write():
    styles = getSampleStyleSheet()
    story = [Paragraph("Talegaon Distribution Centre: Warehouse Operations Manual (specimen)", styles["Heading1"]),
             Spacer(1, 12),
             Paragraph("This manual is a specimen written for software testing. The site, the rules and the "
                       "numbers in it are invented. It has 36 clauses, one to a page.", styles["BodyText"]),
             PageBreak()]
    for code, title, sentences in CLAUSES:
        story.append(Paragraph(f"Clause {code}: {title}", styles["Heading2"]))
        story.append(Spacer(1, 10))
        for sentence in sentences:
            story.append(Paragraph(sentence, styles["BodyText"]))
            story.append(Spacer(1, 8))
        story.append(PageBreak())
    path = HERE / "Warehouse_manual_specimen.pdf"
    SimpleDocTemplate(str(path), pagesize=A4, title=path.name).build(story)
    print("wrote", path)


if __name__ == "__main__":
    write()
