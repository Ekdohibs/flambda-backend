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

(* [plain_returns_unused_statement] of
   FlambdaReaperUnboxingRefinesWithin11Spec.v for the tables of the
   compiler's schedule. Nothing here needs review.

   The proof of FlambdaReaperUnboxingRefinesWithin11Proofs.v reads of
   least tables that they are closed and that each tuple is derived by the
   rules ([dead_claim_holds], [unread_no_usages], [ret_claim_holds], by
   induction or case on the derivations). None of the three reads a guard
   of a rule: each looks at which rule concluded a usage, a source or an
   alias, and at the tuples it read. In the tables of the schedule each
   tuple is concluded at a stage by a rule from tuples of the stage, which
   the tables keep (FlambdaReaperScheduleProofs.reached_support), so the
   same cases go through by an induction on the stages
   (FlambdaReaperScheduleProofs.stage_ind), the tuples read by a rule
   being in the tables. [plain_reads] of
   FlambdaReaperUnboxingRefinesWithin11ReadsProofs.v reads only that the
   tables are closed; [sched_plain_reads] is [plain_reads_g] there. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin10Proofs
  FlambdaReaperUnboxingRefinesWithin11IsolatedProofs
  FlambdaReaperUnboxingRefinesWithin11ReadsProofs
  FlambdaReaperScheduleProofs FlambdaReaperUnboxingRefinesWithin11Proofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin11ReadsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W11P.
  Import FlambdaReaperUnboxingRefinesWithin11Proofs.
  Abbreviation dead_set := dead_set (only parsing).
  Abbreviation dead_claim := dead_claim (only parsing).
  Abbreviation ret_claim := ret_claim (only parsing).
  Abbreviation iso_parts := iso_parts (only parsing).
  Abbreviation dead_no_constructor := dead_no_constructor (only parsing).
  Abbreviation returns_unused_of_claims :=
    returns_unused_of_claims (only parsing).
End W11P.

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* Splits a conjunction of tests. *)
Ltac split_tests H :=
  repeat match type of H with
  | (_ && _) = true =>
    let H' := fresh H in apply andb_true_iff in H as [H H']
  end.

(* A test [forallb] read at a member. *)
Lemma forallb_at {A : Type} (p : A -> bool) (l : list A) (x : A) :
  forallb p l = true -> x ∈ l -> p x = true.
Proof. intros H Hx. rewrite forallb_forall in H. exact (H x Hx). Qed.

(* ======================================================================== *)
(* The reads of the returns                                                 *)
(* ======================================================================== *)

(* [plain_reads] of FlambdaReaperUnboxingRefinesWithin11ReadsProofs.v for
   the tables of the schedule: its proof reads only that they are
   closed. *)
Theorem sched_plain_reads (flag : reaper_preserve_direct_calls)
    (u : unit_interface)
    (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  valued_unit e = true ->
  ∃ Dn : node -> Prop,
    (∀ w, Dn w ->
       (∀ fr, (w, fr) ∈ f_alias (traverse_unit flag u e) -> False)
       ∧ (∀ c fr, (c, w, fr) ∈ f_propagate (traverse_unit flag u e) ->
            s_has_usage (solution_of_tables T) c = false)
       ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source (traverse_unit flag u e)
            -> False)
       ∧ (∀ i t, (w, i, t) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ b i, (b, i, w) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ f fr, (w, f, fr) ∈ f_constructor (traverse_unit flag u e) -> False)
       ∧ (∀ f b, (w, f, b) ∈ f_accessor (traverse_unit flag u e) -> Dn b))
    ∧ (∀ to_ f w, (to_, f, w) ∈ f_accessor (traverse_unit flag u e) ->
         is_return_field f = true ->
         s_has_usage (solution_of_tables T) to_ = true
         ∨ is_return_node (traverse_unit flag u e) to_ = true
         ∨ unread (traverse_unit flag u e) to_ = true ∨ Dn w).
Proof.
  intros Hpu Hpr Hleast.
  exact (FlambdaReaperUnboxingRefinesWithin11ReadsProofs.plain_reads_g flag u
           e T pdc Hpu Hpr
           (FlambdaReaperSolutionProofs.check_closed_sound _ _ _
              (proj2 Hleast))).
Qed.
(* ======================================================================== *)
(* The returns of the witnesses, in the tables of the schedule              *)
(* ======================================================================== *)

Section Graph.

Variable F : facts.
Variable T : tables.
Hypothesis Hsched : schedule_solution (fun _ => false) F T.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation Sol := (solution_of_tables T).

Lemma sched_closed : closed (fun _ => false) G Sol.
Proof.
  exact (FlambdaReaperSolutionProofs.check_closed_sound _ F T
           (proj2 Hsched)).
Qed.

(* No rule concludes an escaping field: there is no local field. *)
Lemma sched_no_escaping (r : field) (x : node) :
  holds Sol (Atom_escaping_field r x) = true -> False.
Proof.
  intros H.
  refine (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
            (fun a => match a with
                      | Atom_escaping_field _ _ => False
                      | _ => True
                      end) _ (proj1 Hsched) (Atom_escaping_field r x) H).
  intros f s U a _ _ _ Hc.
  destruct Hc; cbn beta iota; trivial; discriminate.
Qed.

(* Nor at a stage within the tables. *)
Lemma sched_no_escaping_in (V : tables) :
  (∀ b : atom,
     holds (solution_of_tables V) b = true -> holds Sol b = true) ->
  ∀ (r : field) (x : node),
    s_escaping_field (solution_of_tables V) r x = true -> False.
Proof.
  intros Hincl r x H.
  exact (sched_no_escaping r x (Hincl (Atom_escaping_field r x) H)).
Qed.

(* Each tuple of the tables is concluded at a stage within them. *)
Lemma sched_support (a : atom) :
  holds Sol a = true ->
  ∃ (first second : bool) (V : tables),
    (∀ b : atom,
       holds (solution_of_tables V) b = true -> holds Sol b = true)
    ∧ concludes (fun _ => false) G first second (solution_of_tables V) a.
Proof.
  intros H.
  destruct (FlambdaReaperScheduleProofs.reached_support _ F T
              (proj1 Hsched) a H) as (f & s & V & _ & Hincl & Hc).
  exists f, s, V. split; [ exact Hincl | exact Hc ].
Qed.

Section Dead.

Variable Dn : node -> Prop.
Hypothesis HDn : W11P.dead_set F T Dn.

Lemma dead_claim_holds (a : atom) :
  holds Sol a = true -> W11P.dead_claim Dn a.
Proof.
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           (W11P.dead_claim Dn)); [ | exact (proj1 Hsched) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn;
    cbn [FlambdaReaperUnboxingRefinesWithin11Proofs.dead_claim] in *;
    try exact I;
    intros Hx; try reflexivity;
    pose proof (HDn _ Hx) as (h1 & h2 & h3 & h4 & h5 & h6 & h7); unfold_rels.
  - (* alias_input *) eauto.
  - (* alias_propagate *)
    pose proof (Hincl (Atom_any_usage if_used) H0) as Hh. cbn in Hh.
    pose proof (has_usage_any _ _ _ sched_closed _ Hh) as Hu.
    pose proof (h2 _ _ H1) as Hn. cbn in Hu, Hn. congruence.
  - (* alias_if_any_source *) eauto.
  - (* alias_constructor_usage *)
    pose proof (h7 _ _ H3) as Hdb.
    pose proof (IH (Atom_usages base base_use) H1 Hdb) as Eb. subst base.
    exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 (HDn _ Hdb))))))
             _ _ H0).
  - (* alias_local_constructor_usage *) discriminate.
  - (* alias_parameter_usage *) eauto.
  - (* alias_accessor_source *)
    exact (IH (Atom_sources base base_source) H1 (h7 _ _ H0)).
  - (* alias_local_accessor_source *) discriminate.
  - (* alias_escaping_reading *)
    exact (sched_no_escaping _ _ (Hincl (Atom_escaping_field relation from)
                                    H0)).
  - (* alias_argument_source *) eauto.
  - (* usages_alias *)
    pose proof (IH (Atom_usages to_ usage) H0 Hx) as E. subst to_.
    exfalso. exact (IH (Atom_alias usage from) H2 Hx).
  - (* sources_constructor *) eauto.
  - (* sources_parameter *) eauto.
  - (* sources_alias *) exact (IH (Atom_alias to_ from) H2 Hx).
Qed.

Lemma dead_no_usages (b x : node) :
  Dn x -> holds Sol (Atom_usages b x) = true -> b = x.
Proof. intros Hx Hd. exact (dead_claim_holds _ Hd Hx). Qed.

Lemma dead_no_sources (x s : node) :
  Dn x -> holds Sol (Atom_sources x s) = true -> False.
Proof. intros Hx Hd. exact (dead_claim_holds _ Hd Hx). Qed.

End Dead.

Lemma unread_no_usages (x u : node) :
  unread F x = true -> holds Sol (Atom_usages x u) = true -> False.
Proof.
  intros Hu Hd. unfold unread in Hu. split_tests Hu.
  assert (Ha : ∀ t f, (t, f, x) ∈ f_accessor F -> False).
  { intros t f Hin. pose proof (forallb_at _ _ _ Hu Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hg1 : ∀ i b, (x, i, b) ∈ f_argument F -> False).
  { intros i b Hin. pose proof (forallb_at _ _ _ Hu4 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hg2 : ∀ fr i, (fr, i, x) ∈ f_argument F -> False).
  { intros fr i Hin. pose proof (forallb_at _ _ _ Hu4 Hin) as E. cbn in E.
    rewrite node_eqb_refl, orb_true_r in E. cbn in E. discriminate E. }
  assert (Hal : ∀ t, (t, x) ∈ f_alias F -> False).
  { intros t Hin. pose proof (forallb_at _ _ _ Hu3 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hp : ∀ c t, (c, t, x) ∈ f_propagate F -> False).
  { intros c t Hin. pose proof (forallb_at _ _ _ Hu2 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hi : ∀ c t, (c, t, x) ∈ f_alias_if_any_source F -> False).
  { intros c t Hin. pose proof (forallb_at _ _ _ Hu1 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hc : ∀ b f, (b, f, x) ∈ f_constructor F -> False).
  { intros b f Hin. pose proof (forallb_at _ _ _ Hu0 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  destruct (sched_support _ Hd) as (f0 & s0 & V & Hincl & Hcn).
  inversion Hcn; subst; [ unfold_rels; eauto | unfold_rels; eauto | ].
  match goal with
  | H : s_alias _ ?t x = true |- _ =>
    destruct (sched_support (Atom_alias t x) (Hincl (Atom_alias t x) H))
      as (f1 & s1 & V1 & Hincl1 & Hcn1)
  end.
  inversion Hcn1; subst;
    try (exfalso; eapply (sched_no_escaping_in V1 Hincl1); eassumption);
    unfold_rels; try discriminate; eauto.
Qed.


Section Returns.

Variable Dn : node -> Prop.
Hypothesis HDn : W11P.dead_set F T Dn.
Hypothesis Hiso : returns_isolated F = true.
Hypothesis Hrr :
  ∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
    s_has_usage Sol to_ = true ∨ is_return_node F to_ = true
    ∨ unread F to_ = true ∨ Dn w.

Lemma ret_claim_holds (a : atom) :
  holds Sol a = true -> W11P.ret_claim F T a.
Proof.
  destruct (W11P.iso_parts F Hiso) as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           (W11P.ret_claim F T)); [ | exact (proj1 Hsched) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn [FlambdaReaperUnboxingRefinesWithin11Proofs.ret_claim] in *;
    try exact I; intros Hr Hn.
  - (* usages_accessor *)
    unfold_rels. rewrite (Ia _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_argument *)
    unfold_rels. rewrite (Ig2 _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_alias *)
    pose proof (IH (Atom_usages to_ usage) H0) as IH0.
    cbn [FlambdaReaperUnboxingRefinesWithin11Proofs.ret_claim] in IH0.
    pose proof (Hincl (Atom_usages to_ usage) H0) as Hut.
    pose proof (Hincl (Atom_alias to_ from) H2) as Hal. cbn [holds] in Hal.
    assert (Hnt : s_has_usage Sol to_ = false).
    { destruct (s_has_usage Sol to_) eqn:Et; [ | reflexivity ].
      pose proof (has_usage_alias _ _ _ sched_closed _ _ Et Hal) as Hf.
      cbn in Hf. cbn in Hn. congruence. }
    destruct (FlambdaReaperScheduleProofs.reached_support _ F U HU
                (Atom_alias to_ from) H2) as (f1 & s1 & V & _ & HVU & Hc1).
    assert (HVT : ∀ b : atom,
               holds (solution_of_tables V) b = true -> holds Sol b = true)
      by (intros b Hb; exact (Hincl b (HVU b Hb))).
    clear H H0 H1 H2 H3.
    inversion Hc1; subst;
      try (exfalso; eapply (sched_no_escaping_in V HVT); eassumption);
      unfold_rels.
    + match goal with
      | H : (_, _) ∈ f_alias F |- _ => rewrite (Ial _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_propagate F |- _ => rewrite (Ip _ _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_alias_if_any_source F |- _ =>
        rewrite (Ii _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_constructor_usage *)
      match goal with
      | Hc0 : (?b, ?rel, _) ∈ f_constructor F,
        Hu0 : mem_pair ?b ?bu (t_usages V) = true,
        Ha0 : (_, ?rel, ?bu) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_usages b bu) Hu0) as Hbu;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | E]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (unread_no_usages _ _ E Hut)
        | pose proof (dead_no_usages Dn HDn _ _ E Hbu) as Eb;
          rewrite <- Eb in E;
          exact (W11P.dead_no_constructor F T Dn HDn _ _ _ E Hc0) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_accessor_source *)
      match goal with
      | Hc0 : (?bs, ?rel, _) ∈ f_constructor F,
        Hs0 : mem_pair ?b ?bs (t_sources V) = true,
        Ha0 : (_, ?rel, ?b) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_sources b bs) Hs0) as Hbs;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | E]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (unread_no_usages _ _ E Hut)
        | exact (dead_no_sources Dn HDn _ _ E Hbs) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
Qed.

End Returns.

End Graph.

(* The class of the statements, with a set of nodes that nothing reaches in
   place of [return_reads_ok]. *)
Lemma sched_returns_unused_of_set (F : facts) (T : tables)
    (Dn : node -> Prop) :
  schedule_solution (fun _ => false) F T ->
  returns_isolated F = true ->
  W11P.dead_set F T Dn ->
  (∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
     s_has_usage (solution_of_tables T) to_ = true
     ∨ is_return_node F to_ = true ∨ unread F to_ = true ∨ Dn w) ->
  returns_unused_ok F T = true.
Proof.
  intros Hsched Hiso HDn Hrr. apply W11P.returns_unused_of_claims.
  intros n y Hu.
  exact (ret_claim_holds F T Hsched Dn HDn Hiso Hrr (Atom_usages n y) Hu).
Qed.

(* [plain_returns_unused_statement] for the tables of the schedule. *)
Theorem sched_plain_returns_unused_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  valued_unit e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr HS Hvu.
  destruct (sched_plain_reads flag u e T pdc Hpu Hpr HS Hvu)
    as (Dn & HDn & Hrr).
  exact (sched_returns_unused_of_set _ T Dn HS
           (FlambdaReaperUnboxingRefinesWithin11IsolatedProofs
            .plain_unit_isolated flag u e Hpu)
           HDn Hrr).
Qed.
