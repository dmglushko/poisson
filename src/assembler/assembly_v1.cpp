#include <iostream>
#include <vector>
#include <iomanip>
#include <cmath>
#include <Eigen/Dense>
#include <Eigen/Sparse>


// PDE FEM SOLVER: Works with Makefile in VSCode terminal!!
// INPUT: 4 coordinates nodes of each element

//Steps: 
// 1. Construct 'G' matrix using node coordinates
// 2. Compute the inverse for 'G^-1'
// 3. Splice 'G^-1' matx to get 'B' matx
// 4. Compute 'K' from 'B' and 'B^T'
// 5. 'M' matx should be preconmpiled as it is independent of the node coordinates
// 6. Assemble 'A' from 'K' + 'M'.
// 7. 'f' assembled by Johannes method (find 'lambda_i' val at location of point charge for f_i)


using Mat4 = Eigen::Matrix4d; //4x4
using Mat43 = Eigen::Matrix<double, 4,3>; //4x3
using Mat34 = Eigen::Matrix<double, 3,4>; //3x4
using SpMat = Eigen::SparseMatrix<double>;
using Triplet = Eigen::Triplet<double>;


const Mat4 M_0 = (Mat4() << 2,1,1,1,
                            1,2,1,1,
                            1,1,2,1,
                            1,1,1,2).finished();



//
//Stiffness Matx function. The following ASSUMES X = <<  x1, y1, z1
//                                                       x2, y2, z2
//                                                       x3, y3, z3
//                                                       x4, y4, z4 

Mat4 InvG(const Mat43& X, double& Ve){
    Mat4 G;
    G.col(0).setOnes();
    G.block<4,3>(0,1) = X;
    Ve = std::abs(G.determinant()) / 6.0;
    return G.inverse();
}

Mat4 StiffMatx(const Mat43& X,double epsilon, double& Ve){

    Mat4 G_inv = InvG(X, Ve);
    Mat34 B = G_inv.bottomRows<3>();

    return epsilon*Ve*(B.transpose() * B);
}

// Mass Matx function
Mat4 MassMatx(double epsilon, double k0, double Ve){
    const double c = (epsilon*k0*k0*Ve)/20.0;
    return c*M_0;
}

// F vector
// Barycentric coordinates (lambda_1..lambda_4) of point p in the element with vertices X.
Eigen::RowVector4d Barycentric(const Mat43& X, const Eigen::Vector3d& p)
{
    double Ve;
    Mat4 G_inv = InvG(X, Ve);
    Eigen::RowVector4d xrow(1.0, p(0), p(1), p(2));   // [1 x y z]
    return xrow * G_inv;                              // lambda = [1 x y z] G^-1
}

// Source vector from point charges.
//   charge_pos: Nq x 3 (same length unit as nodes), charge_q: Nq values (Coulomb)
Eigen::VectorXd f_assembled(const Eigen::MatrixXd& nodes,
                            const Eigen::MatrixXi& elems,
                            const Eigen::MatrixXd& charge_pos,
                            const std::vector<double>& charge_q)
{
    const int N  = static_cast<int>(nodes.rows());
    const int Ne = static_cast<int>(elems.rows());
    const int Nq = static_cast<int>(charge_pos.rows());
    const double tol = 1e-12;

    Eigen::VectorXd f = Eigen::VectorXd::Zero(N);

    for (int p = 0; p < Nq; ++p) {
        Eigen::Vector3d xp = charge_pos.row(p).transpose();
        bool found = false;

        for (int e = 0; e < Ne && !found; ++e) {
            Mat43 X;
            for (int i = 0; i < 4; ++i)
                X.row(i) = nodes.row(elems(e, i));

            Eigen::RowVector4d lam = Barycentric(X, xp);

            if (lam.minCoeff() >= -tol) {                 // all lambda_i >= 0: inside
                for (int i = 0; i < 4; ++i)
                    f(elems(e, i)) += charge_q[p] * lam(i);
                found = true;
            }
        }
        if (!found)
            std::cerr << "Warning: charge " << p << " lies outside the mesh\n";
    }
    return f;
}

// Global Matrix A = K+M

SpMat A_assembled(const Eigen::MatrixXd& nodes, //N x 3 matrix, each row: (x,y,z)
                  const Eigen::MatrixXi& elems, //Ne x 4 int matrix, each row lists the four node ids of an element
                  const std::vector<double>& eps_e,
                  double k0)
{
    const int N  = static_cast<int>(nodes.rows()); //global no. of nodes
    const int Ne = static_cast<int>(elems.rows()); //global no. of elems

    std::vector<Triplet> triplets; //Eigen stores entries as triplet (row,column,value)       
    triplets.reserve(16 * Ne); //Reserve memory. Each element adds 4x4=16 triplets. 

    for (int e = 0; e < Ne; ++e) {               //for every elem, e
        Mat43 X;                            
        for (int i = 0; i < 4; ++i)         
            X.row(i) = nodes.row(elems(e, i));   //gather node coords for elem, e

        double Ve;
        Mat4 Ke = StiffMatx(X, eps_e[e], Ve);
        Mat4 Me = MassMatx(eps_e[e], k0, Ve);
        Mat4 Ae = Ke + Me;  

        //the following ensures that one triplet appended (not two) for (i,j) in A_ij = K_ij + M_ij
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                triplets.emplace_back(elems(e, i), elems(e, j), Ae(i, j)); //(global row, global column, value)
    }

    SpMat A(N, N);
    A.setFromTriplets(triplets.begin(), triplets.end());   // Sums vals with same (row,col), the += in assembly
    return A;
}

int main(){
    // Two tetrahedra sharing the face 1-2-3
    Eigen::MatrixXd nodes(5, 3);
    nodes << 0, 0, 0,
             1, 0, 0,
             0, 1, 0,
             0, 0, 1,
             1, 1, 1;

    Eigen::MatrixXi elems(2, 4);
    elems << 0, 1, 2, 3,
             1, 2, 3, 4;

    std::vector<double> eps_e = {1.0, 1.0};
    double k0 = 0.0;                     // pure Poisson, to check against the hand result

    SpMat A = A_assembled(nodes, elems, eps_e, k0);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "12 * A =\n" << 12.0 * Eigen::MatrixXd(A) << "\n\n"; //multiplied by 12 to provide whole numbers

    Eigen::VectorXd ones = Eigen::VectorXd::Ones(A.rows());
    std::cout << "||A * 1|| = " << (A * ones).norm() << "  (expect 0 for k0 = 0)\n";

    //std::cout << "Mass Matrix: \n" << M << std::endl;
    //std::cout << "Stiffness Matrix: \n" << K << std::endl;

    //F vector test
    Eigen::MatrixXd cpos(3, 3);
    cpos << 1.0, 0.0, 0.0,        // exactly on node 1
        0.25, 0.25, 0.25,     // inside element 0 (centroid of nodes 0,1,2,3)
        0.0,  0.0,  0.0;      // exactly on node 0
    std::vector<double> cq = {1.0, 1.0, 1.0};

    Eigen::VectorXd f = f_assembled(nodes, elems, cpos, cq);
    std::cout << "f = " << f.transpose() << "\n";
    std::cout << "sum(f) = " << f.sum() << "  (expect 3 = total charge)\n";
}



