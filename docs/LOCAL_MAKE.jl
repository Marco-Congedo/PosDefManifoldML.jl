# Build the documentation locally
# This is useful to check the documentation before deploying

using Pkg
Pkg.activate(@__DIR__)
using Documenter
using PosDefManifoldML

makedocs(
   sitename="PosDefManifoldML",
   format = Documenter.HTML((prettyurls = false)), # ELIMINATE pretty URL for deploying
   authors="Marco Congedo, Saloni Jain, Fahim Doumi, Anton Andreev",
   modules=[PosDefManifoldML],
   remotes = nothing, # disable source links locally (local build has no git remote for the depot copy)
   pages =
   [
      "index.md",
      "Tutorial" => "tutorial.md",
      "Main Module" => "MainModule.md",
      "Tools" => "tools.md",

      "ML Models: PD Manifold" => Any[
                  "Minimum Distance to Mean" => "mdm.md",
      ],
      "ML Models: PD Tangent Space" => Any[
                  "Elastic-Net Logistic Regression" => "enlr.md",
                  "Support-Vector Machine" => "svm.md",
      ],
      "Fit, Predict, CV" => "cv.md",
      "Statistics" => Any[
         "Descriptive" => "stats_descriptive.md",
         "Inferential" => "stats_inferential.md",
      ],    
      "Conditioners & Pipelines" => "conditioners.md",
      "How to contribute" => "contribute.md", 
   ]
)
