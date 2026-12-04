(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of FlambdaReaperCodeAgeScheduleSpec.v. Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperCallingConventionsSpec
  FlambdaCodeAgeCallsSpec FlambdaReaperCodeAgeSpec
  FlambdaReaperScheduleSpec FlambdaReaperCodeAgeScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperScheduleProofs
  FlambdaReaperCodeAgeProofs.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaCodeAgeRelation FlambdaCodeAgeRelationSpec.
Import ListNotations.

Module CA.
  Import FlambdaReaperCodeAgeProofs.
  Abbreviation refines_observably_aged_of_defined :=
    refines_observably_aged_of_defined (only parsing).
  Abbreviation rebuild_cc_fixed_refines_observably :=
    rebuild_cc_fixed_refines_observably (only parsing).
End CA.

Module SC.
  Import FlambdaReaperScheduleProofs.
  Abbreviation schedule_rebuild_refines_observably :=
    schedule_rebuild_refines_observably (only parsing).
  Abbreviation schedule_rebuild_cc_auto_refines_observably :=
    schedule_rebuild_cc_auto_refines_observably (only parsing).
  Abbreviation schedule_field_used_exact := schedule_field_used_exact
    (only parsing).
  Abbreviation schedule_apply_widgets := schedule_apply_widgets
    (only parsing).
End SC.

Theorem schedule_rebuild_refines_aged :
  schedule_rebuild_refines_aged_statement.
Proof.
  intros flag is_local u e T preserve_direct_calls age_of Hslots Hlocal
    Hfrag Hkinds Hres Hwf Hexits Hsched Hnw.
  apply CA.refines_observably_aged_of_defined; [ | exact Hnw ].
  exact (SC.schedule_rebuild_refines_observably flag is_local u e T
           preserve_direct_calls Hslots Hlocal Hfrag Hkinds Hres Hwf Hexits
           Hsched).
Qed.

Theorem schedule_rebuild_cc_auto_refines_aged :
  schedule_rebuild_cc_auto_refines_aged_statement.
Proof.
  intros is_local u e T preserve_direct_calls age_of Hslots Hlocal Hfrag
    Hkinds Hres Hwf Hexits Hsched Hnw.
  apply CA.refines_observably_aged_of_defined; [ | exact Hnw ].
  exact (SC.schedule_rebuild_cc_auto_refines_observably is_local u e T
           preserve_direct_calls Hslots Hlocal Hfrag Hkinds Hres Hwf Hexits
           Hsched).
Qed.

Theorem schedule_rebuild_cc_fixed_refines_observably :
  schedule_rebuild_cc_fixed_refines_observably_statement.
Proof.
  intros is_local u e T preserve_direct_calls rel Hslots Hlocal Hfrag Hkinds
    Hres Hwf Hexits Hsched.
  apply (CA.rebuild_cc_fixed_refines_observably Auto is_local u e T
           (derive_cannot_change (traverse_unit Auto u e) T)
           preserve_direct_calls rel Hslots Hlocal Hfrag Hkinds Hres Hwf
           Hexits).
  - exact (proj2 Hsched).
  - exact (SC.schedule_field_used_exact _ _ _ Hsched).
  - exact (proj1
             (FlambdaReaperCallingConventionsProofs.derive_cannot_change_least
                _ _)).
  - exact (SC.schedule_apply_widgets _ _ _ Hslots Hsched
             (FlambdaReaperLeastProofs.traverse_widgets_read_only u e)).
Qed.

Theorem schedule_rebuild_cc_fixed_refines_aged :
  schedule_rebuild_cc_fixed_refines_aged_statement.
Proof.
  intros is_local u e T preserve_direct_calls rel age_of Hslots Hlocal Hfrag
    Hkinds Hres Hwf Hexits Hsched Hnw.
  apply CA.refines_observably_aged_of_defined; [ | exact Hnw ].
  exact (schedule_rebuild_cc_fixed_refines_observably is_local u e T
           preserve_direct_calls rel Hslots Hlocal Hfrag Hkinds Hres Hwf
           Hexits Hsched).
Qed.
