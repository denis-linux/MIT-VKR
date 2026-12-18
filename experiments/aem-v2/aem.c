/* C11 bounded-memory exact greedy 1-NN prototype selector.
 * Input features uint8_t in [0,16], 64-dimensional (Digits benchmark).
 * All arrays caller-owned except selector workspace; no external libraries.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#define DIM 64
#define CLASSES 10
#define NONE UINT32_MAX

typedef struct {
    uint64_t distance_calls, workspace_bytes, rescanned_rows;
} aem_stats;

static uint16_t dist(const uint8_t *a, const uint8_t *b) {
    unsigned sum=0;
    for (unsigned j=0;j<DIM;j++) {
        int d=(int)a[j]-(int)b[j]; sum+=(unsigned)(d*d);
    }
    return (uint16_t)sum; /* max 64*16*16 = 16384 */
}
static uint16_t getdist(const uint8_t *x, const uint16_t *matrix,
                        size_t n, size_t i, size_t j, aem_stats *s) {
    if(matrix) return matrix[i*n+j];
    s->distance_calls++;
    return dist(x+i*DIM,x+j*DIM);
}
static int nearest2(const uint8_t *x,const uint16_t *matrix,size_t n,
                    const uint8_t *active,size_t i,uint32_t *a,uint32_t *b,aem_stats *s) {
    unsigned d1=UINT_MAX,d2=UINT_MAX;
    *a=*b=NONE;
    for(size_t j=0;j<n;j++) {
        if(j==i || !active[j]) continue;
        unsigned d=getdist(x,matrix,n,i,j,s);
        if(d<d1){d2=d1;*b=*a;d1=d;*a=(uint32_t)j;}
        else if(d<d2){d2=d;*b=(uint32_t)j;}
    }
    return *b!=NONE;
}
/* Returns one ordered deletion sequence up to target; dense and stream
 * have exactly identical choices, including ties. min 2 per class.
 * Workspace counts explicit heap allocations, not RSS/stack/inputs/outputs.
 */
int aem_select(const uint8_t *x,const uint8_t *y,size_t n,size_t target,
               int dense,uint32_t *deleted,aem_stats *s) {
    if(!x||!y||!deleted||!s||n<3||n>INT_MAX||target<3||target>n||
       n>SIZE_MAX/DIM||n>SIZE_MAX/sizeof(uint32_t)||
       (dense && n>SIZE_MAX/n/sizeof(uint16_t))) return 1;
    memset(s,0,sizeof(*s));
    size_t cnt[CLASSES]={0};
    for(size_t i=0;i<n;i++){
        if(y[i]>=CLASSES) return 1;
        cnt[y[i]]++;
        for(unsigned j=0;j<DIM;j++) if(x[i*DIM+j]>16) return 1;
    }
    size_t floor=0;
    for(unsigned c=0;c<CLASSES;c++) floor+=cnt[c]<2?cnt[c]:2;
    if(target<floor) return 1;
    uint8_t *active=malloc(n);
    uint32_t *first=malloc(n*sizeof(*first)),*second=malloc(n*sizeof(*second));
    int32_t *delta=malloc(n*sizeof(*delta));
    uint16_t *matrix=dense?malloc(n*n*sizeof(*matrix)):NULL;
    int rc=2;
    if(!active||!first||!second||!delta||(dense&&!matrix))goto cleanup;
    s->workspace_bytes=n*(sizeof(*active)+sizeof(*first)+sizeof(*second)+sizeof(*delta))+
                        (matrix?n*n*sizeof(*matrix):0);
    memset(active,1,n);
    if(matrix) for(size_t i=0;i<n;i++){
        matrix[i*n+i]=0;
        for(size_t j=i+1;j<n;j++){
            uint16_t d=dist(x+i*DIM,x+j*DIM);
            matrix[i*n+j]=matrix[j*n+i]=d;
            s->distance_calls++;
        }
    }
    for(size_t i=0;i<n;i++) if(!nearest2(x,matrix,n,active,i,&first[i],&second[i],s))goto cleanup;
    for(size_t size=n;size>target;size--){
        memset(delta,0,n*sizeof(*delta));
        for(size_t i=0;i<n;i++)
            delta[first[i]]+=(y[second[i]]!=y[i])-(y[first[i]]!=y[i]);
        int32_t best=INT32_MAX; uint32_t pick=NONE;
        for(size_t j=0;j<n;j++)
            if(active[j]&&cnt[y[j]]>2&&delta[j]<best){best=delta[j];pick=(uint32_t)j;}
        if(pick==NONE)goto cleanup;
        active[pick]=0;cnt[y[pick]]--;deleted[n-size]=pick;
        for(size_t i=0;i<n;i++) if(first[i]==pick||second[i]==pick){
            s->rescanned_rows++;
            if(!nearest2(x,matrix,n,active,i,&first[i],&second[i],s))goto cleanup;
        }
    }
    rc=0;
cleanup:
    free(matrix);free(delta);free(second);free(first);free(active);
    return rc;
}
/* Select mode using a caller-supplied workspace cap. Return 3 if
 * neither fits. Cap covers internal heap workspace only; caller reserves
 * input/output, stack, allocator overhead and other processes separately.
 */
int aem_select_budget(const uint8_t *x,const uint8_t *y,size_t n,size_t target,
                      size_t cap,uint32_t *deleted,aem_stats *s,int *mode) {
    if(!s||!mode||!n||n>SIZE_MAX/13)return 1;
    size_t base=n*13; /* uint8 + 2 uint32 + int32 */
    if(base>cap){memset(s,0,sizeof(*s));*mode=-1;return 3;}
    int dense=(n<=(cap-base)/sizeof(uint16_t)/n);
    *mode=dense;
    return aem_select(x,y,n,target,dense,deleted,s);
}
/* One-pass nearest class and next distinct class. Caller calibrates a gate.
 * Data must use the same validated feature contract as aem_select.
 */
int aem_query(const uint8_t *x,const uint8_t *y,size_t n,const uint8_t *q,
              uint8_t *label,uint16_t *distance,uint16_t *margin) {
    if(!x||!y||!q||!label||!distance||!margin||!n||n>SIZE_MAX/DIM)return 1;
    unsigned best[CLASSES]; size_t pos[CLASSES];
    for(unsigned c=0;c<CLASSES;c++){best[c]=UINT_MAX;pos[c]=SIZE_MAX;}
    for(unsigned j=0;j<DIM;j++)if(q[j]>16)return 1;
    for(size_t i=0;i<n;i++){
        if(y[i]>=CLASSES)return 1;
        /* Stored vectors validated at ingestion; do not revalidate per query. */
        unsigned d=dist(x+i*DIM,q);
        if(d<best[y[i]]){best[y[i]]=d;pos[y[i]]=i;}
    }
    unsigned a=0,b=UINT_MAX;
    for(unsigned c=1;c<CLASSES;c++)
        if(best[c]<best[a]||(best[c]==best[a]&&pos[c]<pos[a]))a=c;
    for(unsigned c=0;c<CLASSES;c++)if(c!=a&&best[c]<b)b=best[c];
    if(b==UINT_MAX)return 2;
    *label=(uint8_t)a;*distance=(uint16_t)best[a];*margin=(uint16_t)(b-best[a]);
    return 0;
}
