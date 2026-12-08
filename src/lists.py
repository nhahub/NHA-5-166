import random
from faker import Faker

fake = Faker("en_US")

EG_FIRST = ["Ahmed", "Mohamed", "Mahmoud", "Omar", "Youssef", "Khaled", "Hassan",
            "Sara", "Nour", "Mona", "Heba", "Layla", "Fatma", "Amira", "Tarek", "Karim"]
EG_LAST = ["Mahmoud", "Ali", "Hassan", "Ibrahim", "Farouk", "Saad", "Nasser",
           "Abdelrahman", "Fahmy", "Salem", "Mansour", "Khalil", "Essam", "Soliman"]

BRANDS_COMPANIES = ["Vodafone", "Orange Egypt", "Etisalat", "Telecom Egypt", "Raya Holding",
                    "Orascom", "Juhayna", "Edita", "Elsewedy Electric", "Talaat Moustafa Group",
                    "Banque Misr", "CIB", "Fawry", "Dell Technologies", "Siemens", "Schneider Electric"]
COMPANY_SUFFIX = ["Ltd", "LLC", "Group", "Industries", "Trading", "Solutions", "Systems", "Logistics"]

CITIES = ["Cairo", "Giza", "Alexandria", "Mansoura", "Tanta", "Assiut", "Sohag", "Aswan",
          "Luxor", "Port Said", "Suez", "Ismailia", "Hurghada", "Dubai", "Riyadh", "Amman"]

PRODUCT_BRANDS = {
    "Dell": ["XPS 15", "Latitude 5440", "OptiPlex 7010", "Inspiron 3520"],
    "HP": ["ProBook 450 G9", "EliteBook 840", "LaserJet Pro M404", "ProDesk 400"],
    "Lenovo": ["ThinkPad T14", "IdeaPad 5", "ThinkCentre M70"],
    "Cisco": ["Catalyst 9200", "Meraki MR36"],
    "Canon": ["imageRUNNER 2630", "PIXMA G3420"],
    "Samsung": ["Galaxy S23", "Galaxy Tab A8", "Odyssey G5"],
    "Logitech": ["MX Keys", "C920", "MX Master 3"],
}

SKILLS = ["Python", "Java", "SQL", "Machine Learning", "Data Analysis", "Project Management",
          "AWS", "Docker", "React", "Excel", "Communication", "Networking"]
JOB_TITLES = ["Software Engineer", "Data Analyst", "Project Manager", "Accountant",
              "Sales Manager", "Network Engineer", "Marketing Specialist", "HR Officer"]
UNIVERSITIES = ["Cairo University", "Ain Shams University", "Alexandria University",
                "Assiut University", "Sohag University", "Mansoura University",
                "American University in Cairo", "Helwan University"]
DEGREES = ["BSc in Computer Science", "BSc in Information Technology", "BA in Business Administration",
           "MSc in Data Science", "BSc in Engineering"]


def person():
    if random.random() < 0.5:
        return f"{random.choice(EG_FIRST)} {random.choice(EG_LAST)}"
    return f"{fake.first_name()} {fake.last_name()}"


def company():
    if random.random() < 0.5:
        return random.choice(BRANDS_COMPANIES)
    return f"{fake.last_name()} {random.choice(COMPANY_SUFFIX)}"


def city():
    return random.choice(CITIES)


def product():
    brand = random.choice(list(PRODUCT_BRANDS))
    return f"{brand} {random.choice(PRODUCT_BRANDS[brand])}"


def skill():
    return random.choice(SKILLS)


def job_title():
    return random.choice(JOB_TITLES)


def university():
    return random.choice(UNIVERSITIES)


def degree():
    return random.choice(DEGREES)