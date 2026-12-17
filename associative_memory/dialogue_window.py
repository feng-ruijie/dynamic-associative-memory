"""Pack coherent dialogue windows under the same budget as single-turn retrieval."""
from collections import defaultdict


def neighborhoods(turns):
    groups=defaultdict(list)
    for mid,t in turns.items():
        groups[t['session']].append(mid)
    return {m:(seq,i) for seq in groups.values() for i,m in enumerate(seq)}


def expand(order,positions,anchors,radius):
    """Keep anchor priority; fill context in rounds without crossing sessions."""
    if anchors<1 or radius<0:
        raise ValueError('Invalid dialogue window')
    top=list(order[:anchors])
    seen=set(top)
    selected=top.copy()
    for n in range(1,radius+1):
        for m in top:
            group,i=positions[m]
            for offset in (n,-n):
                j=i+offset
                if 0<=j<len(group) and group[j] not in seen:
                    selected.append(group[j])
                    seen.add(group[j])
    return selected


def pack_dialogue(order,positions,turns,anchors,radius,token_limit,byte_limit,count):
    """Pack the anchor turns first. Render each local sequence in chronological order."""
    def format_turns(mids):
        groups=defaultdict(list)
        for mid in mids:
            t=turns[mid]
            groups[t['session']].append((t['turn'],mid))
        texts=[]
        ids=[]
        for sid,group in groups.items():
            texts.append(f"{turns[group[0][1]]['date']}, Session #{sid}")
            prev=None
            for i,mid in sorted(group):
                t=turns[mid]
                if prev is not None and prev+1!=i:
                    texts.append('...')
                texts.append(f"Turn {i} {t['speaker']}: {t['text']}")
                ids.append(mid)
                prev=i
        return '\n'.join(texts),ids

    chosen=expand(order,positions,anchors,radius)
    text,ids=format_turns(chosen)
    while chosen and (len(text.encode())>byte_limit or count(text)>token_limit):
        chosen.pop()
        text,ids=format_turns(chosen)
    return text,ids,count(text)
