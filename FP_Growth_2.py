from collections import Counter

min_sup = 5

data=[]
with open(r"F:\1_project_store\2_dev_info\3_data_set\8_algo\fptree\input_2.txt", encoding='utf-8', mode='r') as f:
    lines =f.readlines()
    for line in lines:
        data.append([c for c in line.strip()])
print(data)

class Node():
    def __init__(self, name, parent):
        self.name=name
        self.count=1
        self.parent=parent
        self.children={}
        self.next=None
    def __repr__(self):
        return self.name
def build_fptree(trans, min_sup):
    counter=Counter()
    for t in trans:
        counter.update(t)
    header_table={n:s for n, s in counter.items() if s>= min_sup}
    header_table={n:[header_table[n], None] for n in sorted(header_table, key= lambda x:header_table[x], reverse=True)}
    data_filter=[]
    for t in trans:
        data_filter.append([i for i in header_table if i in t])
    def __insert_node__(td, root):
        first=td[0]
        if first not in root.children:
            new=Node(first, root)
            root.children[first]=new
            if header_table[first][1]==None:
                header_table[first][1]=new
            else:
                current=header_table[first][1]
                while current.next is not None:
                    current=current.next
                current.next = new
        else:
            root.children[first].count+=1
        if len(td)>1:
            __insert_node__(td[1:], root.children[first])
    header_node=Node(None, None)
    for t in data_filter:
        if t:# 注意空值为特殊情况
            __insert_node__(t, header_node)
    return header_table, header_node
def Draw_tree(node, prefix="", isTail=True):
    connector = "└── " if isTail else "├── "
    if node.name:
        print(prefix + connector + node.name) 
    else:
        print(prefix + connector + '') 
    for child in list(node.children.values())[:-1]:
        Draw_tree(child, prefix + ("    " if isTail else "│   "), False)
    if node.children.values():
        Draw_tree(list(node.children.values())[-1], prefix + ("    " if isTail else "│   "), True)
header_table, head_node= build_fptree(data, min_sup)
print(header_table)
print("\nYour tree has been successfully built, shown as follows: ")
Draw_tree(head_node)

fre_patt=[]
def mine_fp(min_sup, header_table, fre_patt, prefix=set()):
    for name, (supp, node) in list(header_table.items())[::-1]:
        cond_pat=[]
        new_fre=prefix.copy()# 不使用copy就无法添加频繁项，添加的全是同一个对象
        new_fre.add(name)
        fre_patt.append([new_fre, supp])
        while node is not None:
            path=[]
            c=node.count
            parent=node.parent
            while parent!=None and parent.name!=None:
                path.append(parent.name)
                parent=parent.parent
            path.reverse()
            if path:    
                for _ in range(c):
                    cond_pat.append(path)
            node = node.next
        htable, hnode=build_fptree(cond_pat, min_sup)
        if htable is not None:
            mine_fp(min_sup, htable, fre_patt, new_fre)
mine_fp(min_sup, header_table, fre_patt)

print("\nFrequent Itemsets (min_sup = {}):".format(min_sup))
for l, s in sorted(fre_patt, key=lambda x:x[1]):
    print(f"{l}: {s}")