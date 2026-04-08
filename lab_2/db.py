import sqlite3

conn = sqlite3.connect("fingerprint_database.db")
cursor = conn.cursor()

cursor.execute("SELECT fingerprint_id FROM fingerprints_new")
print("---------------------\n")
cursor.execute("SELECT fingerprint_image FROM fingerprints_new")
print("---------------------\n")
cursor.execute("SELECT fingerprint_template FROM fingerprints_new")
print(cursor.fetchall())

conn.close()
