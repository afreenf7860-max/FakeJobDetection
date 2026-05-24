red_flags=[

"urgent",
"registration fee",
"payment",
"no experience",
"easy money"

]


def explain(text):

    text=text.lower()

    found=[]

    for word in red_flags:

        if word in text:

            found.append(word)

    return found


sample="""

Urgent hiring

No experience

Registration fee needed

"""


print(
explain(sample)
)