#include <stdio.h>
#include <stdlib.h>
#include <math.h>

typedef struct {
    int n;
    int m;
    int *out_deg;
    int *out_head;
    int *out_next;
    int *out_to;
} Graph;

/* ---------- тестовые данные ---------- */
static const int TEST_N = 4;
static const int TEST_EDGES[][2] = {
    {0, 1}, {0, 2}, {1, 2}, {2, 0}
};
static const int TEST_M = sizeof(TEST_EDGES) / sizeof(TEST_EDGES[0]);

void build_graph(Graph *g) {
    g->n = TEST_N;
    g->m = TEST_M;

    g->out_deg  = (int *)calloc(g->n, sizeof(int));
    g->out_head = (int *)malloc(g->n * sizeof(int));
    g->out_next = (int *)malloc(g->m * sizeof(int));
    g->out_to   = (int *)malloc(g->m * sizeof(int));

    for (int i = 0; i < g->n; i++)
        g->out_head[i] = -1;

    for (int e = 0; e < g->m; e++) {
        int from = TEST_EDGES[e][0];
        int to   = TEST_EDGES[e][1];

        g->out_to[e]      = to;
        g->out_next[e]    = g->out_head[from];
        g->out_head[from] = e;
        g->out_deg[from]++;
    }
}

void init_rank(const Graph *g, double *rank) {
    double init = 1.0 / g->n;
    for (int i = 0; i < g->n; i++)
        rank[i] = init;
}

/* -------------- один шаг PageRank -------------- */
void pagerank_iteration(const Graph *g, const double *rank,
                        double *new_rank, double d) {
    double teleport = (1.0 - d) / g->n;
    double dangling_sum = 0.0;

    for (int i = 0; i < g->n; i++) {
        new_rank[i] = teleport;
        if (g->out_deg[i] == 0)
            dangling_sum += rank[i];
    }

    for (int i = 0; i < g->n; i++) {
        if (g->out_deg[i] == 0)
            continue;
        double share = d * rank[i] / g->out_deg[i];
        for (int e = g->out_head[i]; e != -1; e = g->out_next[e])
            new_rank[g->out_to[e]] += share;
    }

    double dangling_add = d * dangling_sum / g->n;
    for (int i = 0; i < g->n; i++)
        new_rank[i] += dangling_add;
}

double check_convergence(const Graph *g, const double *rank,
                         const double *new_rank) {
    double norm = 0.0;
    for (int i = 0; i < g->n; i++)
        norm += fabs(new_rank[i] - rank[i]);
    return norm;
}

void free_graph(Graph *g) {
    free(g->out_deg);
    free(g->out_head);
    free(g->out_next);
    free(g->out_to);
}

int main(void) {
    double d = 0.85;
    double eps = 1e-6;
    int max_iter = 1000;

    Graph g;
    build_graph(&g);

    double *rank     = (double *)malloc(g.n * sizeof(double));
    double *new_rank = (double *)malloc(g.n * sizeof(double));

    init_rank(&g, rank);

    int iter = 0;
    double norm = 0.0;
    for (iter = 1; iter <= max_iter; iter++) {
        pagerank_iteration(&g, rank, new_rank, d);
        norm = check_convergence(&g, rank, new_rank);

        double *tmp = rank;
        rank = new_rank;
        new_rank = tmp;

        if (norm < eps)
            break;
    }

    double sum = 0.0;
    for (int i = 0; i < g.n; i++)
        sum += rank[i];

    printf("Итераций: %d\n", iter);
    printf("Норма разности: %.10f\n", norm);
    printf("Сумма рангов: %.10f\n", sum);
    printf("\nРанги страниц (по убыванию):\n");

    int *idx = (int *)malloc(g.n * sizeof(int));
    for (int i = 0; i < g.n; i++)
        idx[i] = i;

    for (int i = 0; i < g.n - 1; i++) {
        for (int j = 0; j < g.n - 1 - i; j++) {
            if (rank[idx[j]] < rank[idx[j + 1]]) {
                int t = idx[j];
                idx[j] = idx[j + 1];
                idx[j + 1] = t;
            }
        }
    }

    for (int i = 0; i < g.n; i++)
        printf("Страница %d: %.10f\n", idx[i], rank[idx[i]]);

    free(idx);
    free(rank);
    free(new_rank);
    free_graph(&g);
    return 0;
}