"""Major places to measure drive times to, grouped like the BOXES in app/shared/tools/osm.py.

Each is (name, latitude, longitude): one point standing for the whole area. These are
approximate centres. Check them on a map before relying on the times.
"""

DESTINATIONS: dict[str, list[tuple[str, float, float]]] = {
    "greater_cairo": [
        # Cairo
        ("Downtown Cairo (Tahrir Square)", 30.0444, 31.2357),
        ("Ramses Square", 30.0626, 31.2468),
        ("Shubra", 30.1100, 31.2450),
        ("Heliopolis (Korba)", 30.0911, 31.3225),
        ("Nasr City", 30.0580, 31.3420),
        ("Cairo International Airport", 30.1120, 31.4000),
        ("New Cairo (Fifth Settlement)", 30.0300, 31.4700),
        ("Maadi", 29.9602, 31.2569),
        # Giza
        ("Giza Square", 30.0131, 31.2089),
        ("Dokki", 30.0385, 31.2123),
        ("Mohandessin", 30.0561, 31.2003),
        ("Haram (Pyramids area)", 29.9792, 31.1342),
        # New cities
        ("6th of October City", 29.9727, 30.9439),
        ("Sheikh Zayed City", 30.0444, 30.9760),
        ("New Administrative Capital", 30.0275, 31.7650),
        ("El Shorouk City", 30.1200, 31.6050),
        ("Badr City", 30.1300, 31.7150),
        ("El Obour City centre", 30.1938, 31.4602),
        ("10th of Ramadan City", 30.2983, 31.7415),
        # More known places
        ("Madinaty", 30.0917, 31.6306),
        ("Al Rehab City", 30.0580, 31.4930),
        ("Katameya", 29.9900, 31.4100),
        ("Mokattam", 30.0150, 31.3000),
        ("Zamalek", 30.0626, 31.2197),
        ("Garden City", 30.0360, 31.2310),
        ("Sheraton, Heliopolis", 30.1000, 31.3750),
        ("Ain Shams", 30.1310, 31.3300),
        ("El Marg", 30.1630, 31.3370),
        ("El Salam City", 30.1700, 31.4000),
        ("Imbaba", 30.0760, 31.2070),
        ("Faisal", 30.0000, 31.1700),
        ("Helwan", 29.8500, 31.3340),
        ("15th of May City", 29.8400, 31.3800),
    ],
    "sokhna_coast": [
        ("Ain Sokhna", 29.6000, 32.3300),
        ("Sokhna Port", 29.6500, 32.3500),
        ("Zafarana", 29.1100, 32.6500),
    ],
    "new_mansoura": [
        ("New Mansoura", 31.4697, 31.4452),
        ("Mansoura", 31.0379, 31.3815),
    ],
    "new_sohag": [
        ("Sohag", 26.5570, 31.6948),
        ("New Sohag", 26.4410, 31.6745),  # sources disagree: check this one
    ],
}
