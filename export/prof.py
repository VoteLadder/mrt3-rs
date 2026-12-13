import sqlite3,sys
c=sqlite3.connect('file:'+sys.argv[1]+'?mode=ro',uri=True)
q=c.execute
print(q('select count(*),sum(end-start)/1e6,(max(end)-min(start))/1e6 from CUPTI_ACTIVITY_KIND_KERNEL').fetchone())
for row in q('select count(*), round(sum(end-start)/1e6,1), round(avg(end-start)/1e3,1), substr(value,1,110) from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on demangledName=id group by demangledName order by sum(end-start) desc limit 18'):print(*row)
