/* libraries */
#include <math.h>
#include <string.h>
#include <omp.h>

/* array sizes for at most four partons */
#define MAX_PARTONS 4
#define MAX_PAIRS 6
#define MAX_POINTS 32

/* pair geometry of one event */
typedef struct {
    int partons, pairs;
    int first[MAX_PAIRS], second[MAX_PAIRS];
    double direction[MAX_PARTONS][3];
    double difference[MAX_PAIRS][3];
    double planar[MAX_PAIRS], phase[MAX_PAIRS];
} Event;

/* quadrature nodes on [0, 1] */
typedef struct {
    int count;
    const double *node, *weight;
} Rule;

/* insertion sort of a short array */
static void sort_short(double *values, int count)
{

    /* shift each entry down to its place */
    for (int i = 1; i < count; i++) {
        double value = values[i];
        int j = i - 1;
        while (j >= 0 && values[j] > value) {
            values[j + 1] = values[j];
            j--;
        }
        values[j + 1] = value;
    }
}

/* clip to [low, high] */
static double clip(double x, double low, double high)
{
    return x < low ? low : (x > high ? high : x);
}

/* top and bottom z of each boundary circle */
static int circle_extremes(const Event *event, const double *psi, double *points, int count)
{

    /* circle n.d = psi_j - psi_i of every pair */
    for (int k = 0; k < event->pairs; k++) {
        const double *difference = event->difference[k];
        double length = sqrt(difference[0] * difference[0] + difference[1] * difference[1] + difference[2] * difference[2]);
        double height = (psi[event->second[k]] - psi[event->first[k]]) / length;
        double tilt = difference[2] / length;
        if (fabs(height) >= 1.0) continue;

        /* center z plus and minus the half extent */
        double spread = sqrt(1 - height * height) * sqrt(fmax(1 - tilt * tilt, 0.0));
        points[count++] = clip(height * tilt + spread, -1, 1);
        points[count++] = clip(height * tilt - spread, -1, 1);
    }
    return count;
}

/* z where three cells meet */
static int vertex_heights(const Event *event, const double *psi, double *points, int count)
{

    /* two boundary planes of each triple */
    for (int i = 0; i < event->partons; i++)
        for (int j = i + 1; j < event->partons; j++)
            for (int k = j + 1; k < event->partons; k++) {
                double a[3], b[3], line[3], closest[3];
                for (int c = 0; c < 3; c++) {
                    a[c] = event->direction[i][c] - event->direction[j][c];
                    b[c] = event->direction[i][c] - event->direction[k][c];
                }
                double alpha = psi[j] - psi[i];
                double beta = psi[k] - psi[i];

                /* closest point of the common line */
                double a_dot_a = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
                double a_dot_b = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                double b_dot_b = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
                double determinant = fmax(a_dot_a * b_dot_b - a_dot_b * a_dot_b, 1e-300);
                double x = (alpha * b_dot_b - beta * a_dot_b) / determinant;
                double y = (beta * a_dot_a - alpha * a_dot_b) / determinant;
                for (int c = 0; c < 3; c++) closest[c] = x * a[c] + y * b[c];

                /* its crossings with the sphere */
                line[0] = a[1] * b[2] - a[2] * b[1];
                line[1] = a[2] * b[0] - a[0] * b[2];
                line[2] = a[0] * b[1] - a[1] * b[0];
                double reach = 1 - (closest[0] * closest[0] + closest[1] * closest[1] + closest[2] * closest[2]);
                if (reach <= 0) continue;
                double t = sqrt(reach / fmax(line[0] * line[0] + line[1] * line[1] + line[2] * line[2], 1e-300));
                points[count++] = clip(closest[2] + t * line[2], -1, 1);
                points[count++] = clip(closest[2] - t * line[2], -1, 1);
            }
    return count;
}

/* sorted z breakpoints with the poles */
static int breakpoints(const Event *event, const double *psi, double *points)
{

    /* poles, circle extremes, vertices */
    points[0] = -1.0;
    points[1] = 1.0;
    int count = circle_extremes(event, psi, points, 2);
    count = vertex_heights(event, psi, points, count);
    sort_short(points, count);
    return count;
}

/* arcs of one z slice, sorted */
static int slice_arcs(const Event *event, const double *psi, double z, double r, double *arcs)
{

    /* crossings of every pair on the slice */
    int count = 0;
    arcs[count++] = 0.0;
    for (int k = 0; k < event->pairs; k++) {
        double offset = z * event->difference[k][2] + psi[event->first[k]] - psi[event->second[k]];
        double amplitude = r * event->planar[k];
        if (amplitude <= 0 || fabs(offset) >= amplitude) continue;
        double crossing = acos(-offset / amplitude);
        arcs[count++] = fmod(event->phase[k] + crossing + 4 * M_PI, 2 * M_PI);
        arcs[count++] = fmod(event->phase[k] - crossing + 4 * M_PI, 2 * M_PI);
    }

    /* closing point and sort */
    arcs[count++] = 2 * M_PI;
    sort_short(arcs, count);
    return count;
}

/* cell with the largest n.p + psi at one point */
static int owner_at(const Event *event, const double *psi, double z, double r, double angle)
{

    /* argmax over partons */
    double cosine = cos(angle);
    double sine = sin(angle);
    int owner = 0;
    double best = -1e300;
    for (int i = 0; i < event->partons; i++) {
        double value = r * (cosine * event->direction[i][0] + sine * event->direction[i][1]) + z * event->direction[i][2] + psi[i];
        if (value > best) {
            best = value;
            owner = i;
        }
    }
    return owner;
}

/* area, moment and Jacobian pieces of one z slice */
static void slice_integrals(const Event *event, const double *psi, double z, double slice_weight, double *area, double moment[][3], double jacobian[][MAX_PARTONS])
{

    /* arcs of the slice */
    double r = sqrt(fmax(1 - z * z, 0.0));
    double arcs[2 * MAX_PAIRS + 2];
    int count = slice_arcs(event, psi, z, r, arcs);

    /* integrals of 1, x, y, z on each arc */
    int previous = -1;
    for (int m = 0; m + 1 < count; m++) {
        double start = arcs[m];
        double end = arcs[m + 1];
        if (end <= start) continue;
        int owner = owner_at(event, psi, z, r, 0.5 * (start + end));
        area[owner] += slice_weight * (end - start);
        moment[owner][0] += slice_weight * r * (sin(end) - sin(start));
        moment[owner][1] += slice_weight * r * (cos(start) - cos(end));
        moment[owner][2] += slice_weight * z * (end - start);

        /* boundary between this arc and the last one */
        if (previous >= 0 && previous != owner) {
            int a = previous;
            int b = owner;
            double slope = r * ((event->direction[b][0] - event->direction[a][0]) * sin(start) + (event->direction[a][1] - event->direction[b][1]) * cos(start));
            double rate = slice_weight / fmax(fabs(slope), 1e-300);
            jacobian[a][a] += rate;
            jacobian[b][b] += rate;
            jacobian[a][b] -= rate;
            jacobian[b][a] -= rate;
        }
        previous = owner;
    }
}

/* areas, moments and area Jacobian of every cell */
static void cell_integrals(const Event *event, const double *psi, const Rule *rule, double *area, double moment[][3], double jacobian[][MAX_PARTONS])
{

    /* breakpoints and cleared sums */
    double points[MAX_POINTS];
    int count = breakpoints(event, psi, points);
    memset(area, 0, event->partons * sizeof(double));
    memset(moment, 0, event->partons * 3 * sizeof(double));
    memset(jacobian, 0, MAX_PARTONS * MAX_PARTONS * sizeof(double));

    /* z slices */
    for (int interval = 0; interval + 1 < count; interval++) {
        double low = points[interval];
        double width = points[interval + 1] - low;
        if (width <= 0) continue;
        for (int q = 0; q < rule->count; q++) {
            double s = rule->node[q];
            double z = low + width * (1 - cos(M_PI * s)) / 2;
            double slice_weight = width * M_PI * sin(M_PI * s) / 2 * rule->weight[q] / (4 * M_PI);
            slice_integrals(event, psi, z, slice_weight, area, moment, jacobian);
        }
    }
}

/* solve a small linear system in place */
static void solve_linear(double matrix[][MAX_PARTONS], double *vector, int n)
{

    /* elimination with partial pivoting */
    for (int column = 0; column < n; column++) {
        int pivot = column;
        for (int row = column + 1; row < n; row++)
            if (fabs(matrix[row][column]) > fabs(matrix[pivot][column])) pivot = row;
        for (int c = 0; c < n; c++) {
            double swap = matrix[column][c];
            matrix[column][c] = matrix[pivot][c];
            matrix[pivot][c] = swap;
        }
        double swap = vector[column];
        vector[column] = vector[pivot];
        vector[pivot] = swap;
        for (int row = column + 1; row < n; row++) {
            double factor = matrix[row][column] / matrix[column][column];
            for (int c = column; c < n; c++) matrix[row][c] -= factor * matrix[column][c];
            vector[row] -= factor * vector[column];
        }
    }

    /* back substitution */
    for (int row = n - 1; row >= 0; row--) {
        for (int c = row + 1; c < n; c++) vector[row] -= matrix[row][c] * vector[c];
        vector[row] /= matrix[row][row];
    }
}

/* norm and largest entry of the area mismatch */
static double mismatch(const double *energy, const double *area, int n, double *largest)
{

    /* sum of squares and the largest entry */
    double total = 0;
    *largest = 0;
    for (int i = 0; i < n; i++) {
        double difference = energy[i] - area[i];
        total += difference * difference;
        *largest = fmax(*largest, fabs(difference));
    }
    return sqrt(total);
}

/* damped Newton on the dual of one event */
static double solve_event(const Event *event, const double *energy, const Rule *rule, double *residual, int *iterations)
{

    /* state at psi and at the trial point */
    int n = event->partons;
    double psi[MAX_PARTONS] = {0}, trial[MAX_PARTONS], step[MAX_PARTONS];
    double area[MAX_PARTONS], trial_area[MAX_PARTONS];
    double moment[MAX_PARTONS][3], trial_moment[MAX_PARTONS][3];
    double jacobian[MAX_PARTONS][MAX_PARTONS], trial_jacobian[MAX_PARTONS][MAX_PARTONS];
    double largest;

    /* smallest area a step may leave */
    cell_integrals(event, psi, rule, area, moment, jacobian);
    double area_floor = energy[0];
    for (int i = 0; i < n; i++) area_floor = fmin(area_floor, fmin(energy[i], area[i]));
    area_floor *= 0.5;

    /* Newton steps until the areas match */
    double error = mismatch(energy, area, n, &largest);
    *iterations = 0;
    while (largest > 1e-14 && *iterations < 50) {
        (*iterations)++;

        /* Newton step */
        double matrix[MAX_PARTONS][MAX_PARTONS];
        for (int i = 0; i < n; i++) {
            step[i] = energy[i] - area[i];
            for (int j = 0; j < n; j++) matrix[i][j] = jacobian[i][j] + 1.0;
        }
        solve_linear(matrix, step, n);

        /* step length */
        double length = 1.0;
        int accepted = 0;
        for (int halving = 0; halving < 20 && !accepted; halving++, length *= 0.5) {
            for (int i = 0; i < n; i++) trial[i] = psi[i] + length * step[i];
            cell_integrals(event, trial, rule, trial_area, trial_moment, trial_jacobian);
            double smallest = trial_area[0];
            for (int i = 0; i < n; i++) smallest = fmin(smallest, trial_area[i]);
            double trial_largest;
            double trial_error = mismatch(energy, trial_area, n, &trial_largest);
            accepted = smallest >= area_floor && trial_error <= (1 - length / 2) * error;
        }
        if (!accepted) break;

        /* move to the accepted point */
        memcpy(psi, trial, sizeof(psi));
        memcpy(area, trial_area, sizeof(area));
        memcpy(moment, trial_moment, sizeof(moment));
        memcpy(jacobian, trial_jacobian, sizeof(jacobian));
        error = mismatch(energy, area, n, &largest);
    }
    *residual = largest;

    /* dual value */
    double value = 2;
    for (int i = 0; i < n; i++) {
        value += 2 * energy[i] * psi[i] - 2 * psi[i] * area[i];
        for (int c = 0; c < 3; c++) value -= 2 * moment[i][c] * event->direction[i][c];
    }
    return value;
}

/* event geometry and energy fractions */
static void setup_event(const double *p, long index, int partons, Event *event, double *energy)
{

    /* unit directions and energy fractions */
    double total = 0;
    event->partons = partons;
    event->pairs = 0;
    for (int i = 0; i < partons; i++) {
        const double *momentum = p + (index * partons + i) * 4;
        double length = sqrt(momentum[1] * momentum[1] + momentum[2] * momentum[2] + momentum[3] * momentum[3]);
        for (int c = 0; c < 3; c++) event->direction[i][c] = momentum[c + 1] / length;
        energy[i] = momentum[0];
        total += momentum[0];
    }
    for (int i = 0; i < partons; i++) energy[i] /= total;

    /* pair differences and their planar polar form */
    for (int i = 0; i < partons; i++)
        for (int j = i + 1; j < partons; j++) {
            int k = event->pairs++;
            event->first[k] = i;
            event->second[k] = j;
            for (int c = 0; c < 3; c++) event->difference[k][c] = event->direction[i][c] - event->direction[j][c];
            event->planar[k] = hypot(event->difference[k][0], event->difference[k][1]);
            event->phase[k] = atan2(event->difference[k][1], event->difference[k][0]);
        }
}

/* isotropy of a batch, p as (E, px, py, pz) */
void isotropy_batch(const double *p, long events, int partons, const double *node, const double *weight, int count, double *values, double *residuals, int *iterations)
{

    /* quadrature rule */
    Rule rule = {count, node, weight};

    /* events in parallel */
    #pragma omp parallel for schedule(dynamic, 256)
    for (long index = 0; index < events; index++) {
        Event event;
        double energy[MAX_PARTONS];
        setup_event(p, index, partons, &event, energy);
        values[index] = solve_event(&event, energy, &rule, residuals + index, iterations + index);
    }
}

/* worker threads */
void isotropy_threads(int threads)
{
    omp_set_num_threads(threads);
}
