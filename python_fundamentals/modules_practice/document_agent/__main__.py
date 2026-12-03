from .readers import read_document, get_file_type


def main():
    filename = "meeting-notes.txt"

    print(read_document(filename))
    print("File type:", get_file_type(filename))


if __name__ == "__main__":
    main()