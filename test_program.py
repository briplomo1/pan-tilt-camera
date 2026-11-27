import requests
import sys
from bs4 import BeautifulSoup

def print_doc(url):
    response = requests.get(url).text
    HTMLParser = BeautifulSoup(response, "html.parser")
    table = HTMLParser.find("table")
    coordinates = table.find_all("tr")
    print_graphic(coordinates)
  
def print_graphic(coordinates):
    points = {}
    max_x = max_y = 0
    for row in coordinates[1:]:
        cells = []
        for line in row.find_all(["td", "tr"]):
            cells.append(line.get_text(strip=True).lower())
        x, y = int(cells[0]), int(cells[2])
        points[(x, y)] = cells[1]
        max_x, max_y = max(max_x, x), max(max_y, y)
    for y in range(max_y, -1, -1):
        line = ""
        for x in range(max_x + 1):
            line += points.get((x, y), " ")
        print(line)
        
    
def main():
    url = sys.argv[1]
    print_doc(url)
        
if __name__ == "__main__":
  main()