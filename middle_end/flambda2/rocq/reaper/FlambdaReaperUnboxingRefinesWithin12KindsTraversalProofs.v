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

(* The traversal of a unit of the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v that passes [kinded_unit] of
   FlambdaReaperUnboxingRefinesWithin12KindsSpec.v isolates the variables
   that it binds at kind [Region] or [Rec_info] ([nonvalue_isolated]).
   Nothing here needs review.

   A per-fact invariant over the steps of the traversal ([all_good]), as
   in FlambdaReaperUnboxingRefinesWithin10ShapeProofs.v: no fact reads a
   variable of [NV], gives it to a call, holds it in a field or aliases it
   on any source, and an alias or a propagate from a variable of [NV] is
   into one ([good]); the closures of the apply deps and of the closure
   deps are not of [NV]; the nodes of the code deps are made. The
   environment ([env_ok]) relates the parameters of the handlers in scope
   that the check reads to those that the traversal finds, and keeps the
   closures of sets out of [NV]. Each step puts a variable of the term in
   a place that [good] looks at only where the check allows it; the other
   nodes there are made, code ids or the constants. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin12KindsSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperIndirectDeadFramesTraversalProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation prepare_fold_facts := prepare_fold_facts (only parsing).
End W6PP.
Module W10S.
  Import FlambdaReaperUnboxingRefinesWithin10SimProofs.
  Abbreviation grows_traverse_code := grows_traverse_code (only parsing).
End W10S.
Module W10Sh.
  Import FlambdaReaperUnboxingRefinesWithin10ShapeProofs.
  Abbreviation is_made := is_made (only parsing).
  Abbreviation fresh_made := fresh_made (only parsing).
  Abbreviation fresh_list_made := fresh_list_made (only parsing).
  Abbreviation known_witness_facts := known_witness_facts (only parsing).
  Abbreviation unknown_witnesses_made := unknown_witnesses_made (only parsing).
  Abbreviation indexed_of_in := indexed_of_in (only parsing).
End W10Sh.

Section Kinds.

Variable NV : list variable.

Definition nvn (n : node) : Prop := nv_node NV n = true.

Definition good (g : fact) : Prop :=
  match g with
  | Fact_accessor _ _ b => ~ nvn b
  | Fact_argument fr _ b => ~ nvn fr ∧ ~ nvn b
  | Fact_alias to_ fr => nvn fr -> nvn to_
  | Fact_propagate _ to_ fr => nvn fr -> nvn to_
  | Fact_alias_if_any_source _ _ fr => ~ nvn fr
  | Fact_constructor _ _ fr => ~ nvn fr
  | _ => True
  end.

Definition all_good (a : acc) : Prop :=
  (∀ g, g ∈ acc_facts a -> good g)
  ∧ (∀ d, d ∈ acc_apply_deps a -> ~ nvn (ad_apply_closure d))
  ∧ (∀ d, d ∈ acc_closure_deps a ->
       ~ nvn (cld_let_bound_name_of_the_closure d))
  ∧ (∀ id cd, lookup id (acc_code_deps a) = Some cd ->
       ∀ n, n ∈ cd_nodes cd -> W10Sh.is_made n).

Definition env_ok (conts : finite_map (list variable)) (env : traverse_env)
    : Prop :=
  (∀ k params, lookup k conts = Some params ->
     lookup k (FlambdaReaperTraversal.env_conts env)
     = Some (map Node_variable params))
  ∧ (∀ x f y, lookup f (set_closures_of env x) = Some y -> among y NV = false).

Lemma made_nvn (x : node) : W10Sh.is_made x -> ~ nvn x.
Proof. intros (m & ->) H. discriminate H. Qed.

Lemma simple_nvn (s : simple) : nv_simple NV s = false ->
  ~ nvn (node_of_simple s).
Proof.
  intros E H. unfold nvn in H.
  destruct s; cbn [node_of_simple nv_node nv_simple] in E, H;
    try discriminate H. rewrite H in E. discriminate E.
Qed.

Lemma var_nvn (x : variable) : among x NV = false -> ~ nvn (Node_variable x).
Proof.
  intros E H. unfold nvn in H. cbn [nv_node] in H. rewrite H in E.
  discriminate E.
Qed.

Lemma nvn_var (x : variable) : nvn (Node_variable x) -> among x NV = true.
Proof. intros H. exact H. Qed.

Lemma nvn_simple (s : simple) :
  nvn (node_of_simple s) -> nv_simple NV s = true.
Proof.
  intros H. unfold nvn in H.
  destruct s; cbn [node_of_simple nv_node nv_simple] in H |- *;
    first [ exact H | discriminate H ].
Qed.

(* Each fact of a list given by a term, but those the cases name, is
   good. *)
Ltac nog_tac :=
  let g := fresh "g" in let H := fresh "H" in
  intros g H;
  repeat match type of H with
  | In _ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | In _ (map _ _) =>
    let y := fresh "y" in
    apply in_map_iff in H; destruct H as [y [H _]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in
    apply in_flat_map in H; destruct H as [y [_ H]]
  | In _ (_ :: _) => destruct H as [H | H]
  | In _ [] => destruct H
  | In _ (match ?t with _ => _ end) => destruct t
  end;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; cbn [good]; try exact I;
  try (intros Hf; discriminate Hf).

Lemma ag_add (L : list fact) (a : acc) :
  all_good a -> (∀ g, g ∈ L -> good g) -> all_good (add_facts L a).
Proof.
  intros (H1 & H2 & H3 & H4) HL. split; [ | split; [ exact H2 | split;
    [ exact H3 | exact H4 ] ] ].
  intros g Hg. cbn in Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ exact (HL g Hg) | exact (H1 g Hg) ].
Qed.

Lemma ag_keeps (a a' : acc) :
  all_good a -> acc_facts a' = acc_facts a ->
  acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a ->
  acc_code_deps a' = acc_code_deps a -> all_good a'.
Proof.
  intros (H1 & H2 & H3 & H4) E1 E2 E3 E4.
  split; [ | split; [ | split ] ].
  - intros g Hg. rewrite E1 in Hg. exact (H1 g Hg).
  - intros d Hd. rewrite E2 in Hd. exact (H2 d Hd).
  - intros d Hd. rewrite E3 in Hd. exact (H3 d Hd).
  - intros id cd Hl. rewrite E4 in Hl. exact (H4 id cd Hl).
Qed.

Lemma ag_fresh (a : acc) : all_good a -> all_good (snd (fresh a)).
Proof. intros H. exact (ag_keeps a _ H eq_refl eq_refl eq_refl eq_refl). Qed.

Lemma ag_fresh_list (n : nat) (a : acc) :
  all_good a -> all_good (snd (fresh_list n a)).
Proof.
  revert a. induction n as [ | n IH]; intros a H; [ exact H | ].
  cbn [fresh_list]. destruct (fresh a) as [x a0] eqn:E.
  destruct (fresh_list n a0) as [xs a1] eqn:E1. cbn [snd].
  specialize (IH a0). rewrite E1 in IH. apply IH.
  pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_note (s : simple) (a : acc) : all_good a -> all_good (note_simple s a).
Proof.
  intros H. destruct s; exact (ag_keeps a _ H eq_refl eq_refl eq_refl eq_refl).
Qed.

Lemma ag_notes (l : list simple) (a : acc) :
  all_good a -> all_good (note_simples l a).
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_note. exact H.
Qed.

Lemma ag_push_apply (d : apply_dep) (a : acc) :
  all_good a -> ~ nvn (ad_apply_closure d) -> all_good (push_apply_dep d a).
Proof.
  intros (H1 & H2 & H3 & H4) Hd. split; [ exact H1 | split;
    [ | split; [ exact H3 | exact H4 ] ] ].
  intros d' [<- | Hd']; [ exact Hd | exact (H2 d' Hd') ].
Qed.

Lemma ag_push_closure (d : closure_dep) (a : acc) :
  all_good a -> ~ nvn (cld_let_bound_name_of_the_closure d) ->
  all_good (push_closure_dep d a).
Proof.
  intros (H1 & H2 & H3 & H4) Hd. split; [ exact H1 | split;
    [ exact H2 | split; [ | exact H4 ] ] ].
  intros d' [<- | Hd']; [ exact Hd | exact (H3 d' Hd') ].
Qed.

Lemma ag_add_code_dep (id : code_id) (cd : code_dep) (a : acc) :
  all_good a -> (∀ n, n ∈ cd_nodes cd -> W10Sh.is_made n) ->
  all_good (add_code_dep id cd a).
Proof.
  intros (H1 & H2 & H3 & H4) Hc. split; [ exact H1 | split;
    [ exact H2 | split; [ exact H3 | ] ] ].
  intros id' cd' Hl. cbn [add_code_dep acc_code_deps] in Hl.
  rewrite lookup_cons in Hl.
  destruct (Pos.eqb id' id) eqn:E.
  - injection Hl as <-. exact Hc.
  - exact (H4 id' cd' Hl).
Qed.

Lemma ag_find_cont (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  all_good a -> all_good (snd (find_cont env c n a)).
Proof.
  intros H. unfold find_cont. destruct (lookup c _); [ exact H | ].
  destruct (fresh_list n a) as [ps b] eqn:E. cbn [snd].
  apply ag_add; [ | nog_tac ].
  pose proof (ag_fresh_list n a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma find_cont_found (conts : finite_map (list variable))
    (env : traverse_env) (c : continuation) (n : nat) (a : acc)
    (params : list variable) :
  env_ok conts env -> lookup c conts = Some params ->
  fst (find_cont env c n a) = map Node_variable params.
Proof.
  intros Henv L. unfold find_cont. rewrite (proj1 Henv c params L).
  reflexivity.
Qed.

Lemma ag_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  all_good a -> all_good (cond_any_usage env s a).
Proof.
  intros H. unfold cond_any_usage.
  destruct (env_current_code_id env); apply ag_add;
    try (apply ag_note; exact H); nog_tac.
Qed.

Lemma ag_cond_alias (env : traverse_env) (x y : node) (a : acc) :
  ~ nvn x -> all_good a -> all_good (cond_alias env x y a).
Proof.
  intros Hx H. unfold cond_alias.
  destruct (env_current_code_id env) as [id | ]; apply ag_add;
    try exact H; intros g [<- | []]; cbn [good]; intros E; contradiction.
Qed.

(* ======================================================================== *)
(* The [Let]s                                                               *)
(* ======================================================================== *)

Lemma ag_block_deps (base : node) (fields : list simple) (a : acc) :
  (∀ s, s ∈ fields -> nv_simple NV s = false) ->
  all_good a -> all_good (block_deps base fields a).
Proof.
  intros Hf H. unfold block_deps. apply ag_add;
    [ apply ag_notes; exact H | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg].
  - apply in_map_iff in Hg as ([i s] & <- & Hin). cbn [good].
    apply simple_nvn. apply Hf.
    unfold indexed in Hin. apply in_combine_r in Hin. exact Hin.
  - destruct Hg as [<- | [<- | []]]; cbn [good]; intros E; discriminate E.
Qed.

Lemma ag_accessor_fact (x : variable) (f : field) (s : simple) (a : acc) :
  nv_simple NV s = false -> all_good a ->
  all_good (add_fact (Fact_accessor (Node_variable x) f (node_of_simple s))
              (note_simple s a)).
Proof.
  intros Hs H. apply ag_add; [ apply ag_note; exact H | ].
  intros g [<- | []]. cbn [good]. exact (simple_nvn s Hs).
Qed.

Lemma ag_default (env : traverse_env) (x : variable) (p : prim)
    (ns : list node) (a : acc) :
  all_good a ->
  all_good
    (add_facts
       (Fact_any_source (Node_variable x)
        :: map (fun from => Fact_use (Node_variable x) from) ns)
       (if prim_has_arbitrary_effects p then cond_any_usage env (Var x) a
        else a)).
Proof.
  intros H. apply ag_add; [ | nog_tac ].
  destruct (prim_has_arbitrary_effects p);
    [ apply ag_cond_any_usage; exact H | exact H ].
Qed.

Lemma ag_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  kinded_named NV x (Prim p args) = true ->
  all_good a -> all_good (traverse_prim env x p args a).
Proof.
  intros Hk H.
  assert (Ha : (∀ r, p <> Region_primitive r) ->
               ∀ s, s ∈ args -> nv_simple NV s = false).
  { intros Hr s Hs. destruct p; cbn [kinded_named] in Hk;
      try (exfalso; eapply Hr; reflexivity);
      rewrite forallb_forall in Hk; apply negb_true_iff; exact (Hk s Hs). }
  assert (Ha' : (∀ r, p <> Region_primitive r) ->
                ∀ s rest, args = s :: rest -> nv_simple NV s = false).
  { intros Hr s rest E. apply (Ha Hr). rewrite E. left. reflexivity. }
  unfold traverse_prim.
  destruct p as [u | b | v | h | rp];
    [ destruct u | | destruct v | destruct h | destruct rp ];
    try destruct variant_only; try destruct mut;
    try (apply ag_block_deps;
         [ apply Ha; intros r Hr; discriminate Hr | exact H ]);
    destruct args as [ | s0 [ | s1 rest ] ];
    try (apply ag_default; exact H);
    try (apply ag_add;
         [ apply ag_accessor_fact;
           [ apply (Ha' ltac:(intros r Hr; discriminate Hr) s0 [] eq_refl)
           | exact H ] | ]; nog_tac);
    try (apply ag_accessor_fact;
         [ apply (Ha' ltac:(intros r Hr; discriminate Hr) s0 [] eq_refl)
         | exact H ]);
    try exact H.
  all: apply ag_add; [ apply ag_note; exact H | ]; nog_tac.
  all: apply simple_nvn; apply (Ha' ltac:(intros r Hr; discriminate Hr) s0
                                  [] eq_refl).
Qed.

Lemma in_compact_in {A : Type} (w : positive) (s : A)
    (l : finite_map A) :
  (w, s) ∈ compact l -> (w, s) ∈ l.
Proof.
  intros H. apply in_compact in H. exact (lookup_in _ _ _ H).
Qed.

Lemma ag_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) :
  (∀ base code, (base, code) ∈ closures -> ~ nvn base) ->
  (∀ f c, (f, c) ∈ function_slots -> ~ nvn c) ->
  (∀ w s, (w, s) ∈ value_slots -> nv_simple NV s = false) ->
  ∀ a, all_good a ->
  all_good (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  intros Hcl Hfs Hvs. unfold record_set_of_closures_deps.
  induction closures as [ | [base code] closures IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH;
    [ intros b c Hin; apply (Hcl b c); right; exact Hin | ].
  apply ag_add.
  - apply ag_notes. destruct code;
      [ apply ag_push_closure; [ exact H | ] | exact H ].
    exact (Hcl base (Some c) (or_introl eq_refl)).
  - intros g Hg. apply in_app_or in Hg as [Hg | Hg].
    + apply in_map_iff in Hg as ([w s] & <- & Hin). cbn [good].
      apply filter_In in Hin as [Hin _]. apply in_compact_in in Hin.
      exact (simple_nvn s (Hvs w s Hin)).
    + apply in_map_iff in Hg as ([f c] & <- & Hin). cbn [good].
      exact (Hfs f c Hin).
Qed.

(* The closures of a [Closure_of_set]: [x], a variable of the projections
   that follow, or a made node. *)
Lemma closures_names (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc) f name id,
    (f, name, id) ∈ fst (closures_of_set x slot others decls a) ->
    name = Node_variable x
    ∨ (∃ y, lookup f others = Some y ∧ name = Node_variable y)
    ∨ W10Sh.is_made name.
Proof.
  induction decls as [ | [f0 id0] decls IH]; intros a f name id Hin;
    [ destruct Hin | ].
  cbn [closures_of_set] in Hin.
  destruct (Pos.eqb f0 slot) eqn:Es.
  - destruct (closures_of_set x slot others decls a) as [rest c] eqn:E2.
    cbn [fst] in Hin. destruct Hin as [Ei | Hin].
    + injection Ei as -> <- ->. left. reflexivity.
    + pose proof (IH a f name id) as IH'. rewrite E2 in IH'. exact (IH' Hin).
  - destruct (lookup f0 others) as [y | ] eqn:L.
    + destruct (closures_of_set x slot others decls a) as [rest c] eqn:E2.
      cbn [fst] in Hin. destruct Hin as [Ei | Hin].
      * injection Ei as -> <- ->. right. left. exists y. split;
          [ exact L | reflexivity ].
      * pose proof (IH a f name id) as IH'. rewrite E2 in IH'.
        exact (IH' Hin).
    + pose proof (W10Sh.fresh_made a) as M.
      destruct (fresh a) as [n b] eqn:E1. cbn [fst] in M.
      destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
      cbn [fst] in Hin. destruct Hin as [Ei | Hin].
      * injection Ei as -> <- ->. right. right. exact M.
      * pose proof (IH b f name id) as IH'. rewrite E2 in IH'.
        exact (IH' Hin).
Qed.

Lemma ag_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc),
    all_good a -> all_good (snd (closures_of_set x slot others decls a)).
Proof.
  induction decls as [ | [f id] decls IH]; intros a H; [ exact H | ].
  cbn [closures_of_set].
  destruct (if Pos.eqb f slot then (Node_variable x, a)
            else match lookup f others with
                 | Some y => (Node_variable y, a)
                 | None => fresh a
                 end) as [name b] eqn:E.
  assert (Hb : all_good b).
  { destruct (Pos.eqb f slot); [ injection E as _ <-; exact H | ].
    destruct (lookup f others); [ injection E as _ <-; exact H | ].
    pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0. }
  destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
  pose proof (IH b Hb) as H1. rewrite E2 in H1. exact H1.
Qed.

Lemma ag_closure_of_set (conts : finite_map (list variable))
    (env : traverse_env) (x : variable)
    (slot : function_slot) (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (a : acc) :
  env_ok conts env -> among x NV = false ->
  (∀ w s, (w, s) ∈ vs -> nv_simple NV s = false) ->
  all_good a -> all_good (traverse_closure_of_set env x slot decls vs a).
Proof.
  intros Henv Hx Hvs H. unfold traverse_closure_of_set.
  destruct (among slot (map fst (compact decls))); [ | exact H ].
  pose proof (closures_names x slot (set_closures_of env x) (compact decls)
                a) as Hn.
  destruct (closures_of_set x slot (set_closures_of env x) (compact decls) a)
    as [closures b] eqn:E.
  pose proof (ag_closures_of_set x slot (set_closures_of env x)
                (compact decls) a H) as H1.
  rewrite E in H1. cbn [snd fst] in H1, Hn.
  assert (Hok : ∀ f name id, (f, name, id) ∈ closures -> ~ nvn name).
  { intros f name id Hin.
    destruct (Hn f name id Hin) as [-> | [(y & L & ->) | M]].
    - exact (var_nvn x Hx).
    - exact (var_nvn y (proj2 Henv x f y L)).
    - exact (made_nvn name M). }
  apply (ag_record_set env _ _ _); [ | | exact Hvs | exact H1 ].
  - intros base code Hin. apply in_map_iff in Hin as ([[f name] id] & Eq & Hin).
    injection Eq as <- _. exact (Hok f name id Hin).
  - intros f c Hin. apply in_map_iff in Hin as ([[f' name] id] & Eq & Hin).
    injection Eq as <- <-. exact (Hok f' name id Hin).
Qed.

Lemma ag_traverse_named (conts : finite_map (list variable))
    (env : traverse_env) (x : variable) (d : named) (a : acc) :
  env_ok conts env -> kinded_named NV x d = true ->
  all_good a -> all_good (traverse_named env x d a).
Proof.
  intros Henv Hk H.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [traverse_named].
  - apply ag_add; [ apply ag_note; exact H | ].
    intros g [<- | []]. cbn [good]. intros Hs.
    cbn [kinded_named] in Hk. rewrite (nvn_simple s Hs) in Hk.
    cbn [negb orb] in Hk. exact Hk.
  - exact (ag_traverse_prim env x p args a Hk H).
  - cbn [kinded_named] in Hk. apply andb_true_iff in Hk as [Hx Hvs].
    apply negb_true_iff in Hx. rewrite forallb_forall in Hvs.
    apply (ag_record_set env _ _ _); [ | | | exact H ].
    + intros base code [Ei | []]. injection Ei as <- _.
      exact (var_nvn x Hx).
    + intros f c [].
    + intros w s Hin. apply negb_true_iff. exact (Hvs _ Hin).
  - cbn [kinded_named] in Hk. apply andb_true_iff in Hk as [Hx Hvs].
    apply negb_true_iff in Hx. rewrite forallb_forall in Hvs.
    apply (ag_closure_of_set conts env x slot decls vs a Henv Hx);
      [ | exact H ].
    intros w s Hin. apply negb_true_iff. exact (Hvs _ Hin).
  - apply ag_accessor_fact; [ | exact H ]. cbn [kinded_named] in Hk.
    apply negb_true_iff. exact Hk.
  - apply ag_accessor_fact; [ | exact H ]. cbn [kinded_named] in Hk.
    apply negb_true_iff. exact Hk.
  - apply ag_accessor_fact; [ | exact H ]. cbn [kinded_named] in Hk.
    apply negb_true_iff. exact Hk.
Qed.

(* ======================================================================== *)
(* The calls and the continuations                                          *)
(* ======================================================================== *)

Lemma group_in {A : Type} (sizes : list nat) :
  ∀ (l g : list A) (x : A), g ∈ group_by_sizes sizes l -> x ∈ g -> x ∈ l.
Proof.
  induction sizes as [ | n sizes IH]; intros l g x Hg Hx; [ destruct Hg | ].
  cbn [group_by_sizes] in Hg. rewrite <- (firstn_skipn n l).
  apply in_or_app. destruct Hg as [<- | Hg]; [ left; exact Hx | right ].
  exact (IH _ g x Hg Hx).
Qed.

Lemma group_args_in (ap : apply_expr) (g : list simple) (s : simple) :
  g ∈ at_least_one_group (group_by_parameter (ap_args_arity ap) (ap_args ap))
  -> s ∈ g -> s ∈ ap_args ap.
Proof.
  unfold at_least_one_group, group_by_parameter. intros Hg Hs.
  destruct (group_by_sizes _ (ap_args ap)) as [ | g0 gs] eqn:E.
  - destruct Hg as [<- | []]. destruct Hs.
  - rewrite <- E in Hg. exact (group_in _ _ g s Hg Hs).
Qed.

Lemma combine_map_l (l1 : list variable) :
  ∀ (l2 : list simple) (p : node) (s : simple),
    (p, s) ∈ combine (map Node_variable l1) l2 ->
    ∃ q, p = Node_variable q ∧ (q, s) ∈ combine l1 l2.
Proof.
  induction l1 as [ | q l1 IH]; intros l2 p s Hin; [ destruct Hin | ].
  destruct l2 as [ | s0 l2]; [ destruct Hin | ].
  cbn [map combine] in Hin. destruct Hin as [E | Hin].
  - injection E as <- <-. exists q. split; [ reflexivity | left;
                                              reflexivity ].
  - destruct (IH l2 p s Hin) as (q' & -> & Hq). exists q'.
    split; [ reflexivity | right; exact Hq ].
Qed.

Lemma args_to_params_in (params : list variable) (args : list simple)
    (p : node) (s : simple) :
  args_to_params NV params args = true ->
  (p, s) ∈ combine (map Node_variable params) args ->
  nvn (node_of_simple s) -> nvn p.
Proof.
  intros Hk Hin Hs. apply nvn_simple in Hs.
  destruct (combine_map_l params args p s Hin) as (q & -> & Hq).
  unfold args_to_params in Hk.
  pose proof (proj1 (forallb_forall _ _) Hk _ Hq) as E. cbv beta iota in E.
  rewrite Hs in E. cbn [negb orb] in E. exact E.
Qed.

Lemma ag_known_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  (∀ s, s ∈ ap_args ap -> nv_simple NV s = false) ->
  all_good a ->
  all_good (snd (make_known_arity_apply_widget env ap ret exn a)).
Proof.
  intros Hargs H. unfold make_known_arity_apply_widget.
  pose proof (W10Sh.fresh_made a) as M1.
  pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
  destruct (fresh a) as [wit b] eqn:F1. cbn [snd fst] in G0, M1.
  destruct (fresh b) as [cal c] eqn:F2. cbn [snd] in G0.
  pose proof (W10Sh.fresh_made c) as M3.
  destruct (fresh c) as [an d] eqn:F3. cbn [snd fst] in G0, M3 |- *.
  apply ag_cond_alias; [ exact (made_nvn an M3) | ].
  apply ag_add; [ apply ag_notes; exact G0 | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg].
  - apply in_map_iff in Hg as ([i s] & <- & Hin). cbn [good]. split.
    + apply simple_nvn. apply Hargs. unfold indexed in Hin.
      apply in_combine_r in Hin. exact Hin.
    + exact (made_nvn wit M1).
  - apply in_app_or in Hg as [Hg | Hg].
    + apply in_map_iff in Hg as ([i r] & <- & _). cbn [good].
      exact (made_nvn wit M1).
    + destruct Hg as [<- | [<- | [<- | []]]]; cbn [good];
        [ exact (made_nvn wit M1) | exact (made_nvn wit M1) | exact I ].
Qed.

Lemma ag_unknown_deps (ret : list node) (exn cal : node) :
  ∀ (gw : list (list simple * node)) (a : acc),
    (∀ first w, (first, w) ∈ gw ->
       W10Sh.is_made w ∧ ∀ s, s ∈ first -> nv_simple NV s = false) ->
    all_good a -> all_good (unknown_arity_apply_deps ret exn cal gw a).
Proof.
  induction gw as [ | [first w] rest IH]; intros a Hgw H; [ exact H | ].
  cbn [unknown_arity_apply_deps].
  destruct (Hgw first w (or_introl eq_refl)) as [Mw Hf].
  set (b := add_facts _ a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_app_or in Hg as [Hg | Hg].
    - apply in_map_iff in Hg as ([i s] & <- & Hin). cbn [good]. split.
      + apply simple_nvn. apply Hf. unfold indexed in Hin.
        apply in_combine_r in Hin. exact Hin.
      + exact (made_nvn w Mw).
    - destruct Hg as [<- | [<- | []]]; cbn [good]; exact (made_nvn w Mw). }
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | ]. intros g Hg.
    apply in_map_iff in Hg as ([i r] & <- & _). cbn [good].
    exact (made_nvn w Mw).
  - pose proof (W10Sh.fresh_made b) as Mv.
    destruct (fresh b) as [v c] eqn:E. cbn [fst] in Mv. apply IH.
    + intros first' w' Hin. apply Hgw. right. exact Hin.
    + apply ag_add; [ pose proof (ag_fresh b Hb) as G0; rewrite E in G0;
                      exact G0 | ].
      intros g [<- | [<- | []]]; cbn [good];
        [ exact (made_nvn w Mw) | exact (made_nvn v Mv) ].
Qed.

Lemma ag_unknown_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  (∀ s, s ∈ ap_args ap -> nv_simple NV s = false) ->
  all_good a ->
  all_good (snd (make_unknown_arity_apply_widget env ap ret exn a)).
Proof.
  intros Hargs H. unfold make_unknown_arity_apply_widget.
  destruct (fresh a) as [cal b] eqn:F1.
  set (b1 := add_fact (Fact_any_usage cal) b).
  set (groups := at_least_one_group _).
  pose proof (W10Sh.fresh_list_made (length groups) b1) as Mws.
  destruct (fresh_list (length groups) b1) as [ws c] eqn:F2.
  cbn [fst] in Mws.
  set (c1 := note_simples (ap_args ap) c).
  set (d := unknown_arity_apply_deps ret exn cal (combine groups ws) c1).
  pose proof (W10Sh.fresh_made d) as M.
  destruct (fresh d) as [an d1] eqn:F3. cbn [fst] in M.
  assert (Hd1 : all_good d1).
  { pose proof (ag_fresh d) as G0. rewrite F3 in G0. apply G0.
    apply ag_unknown_deps.
    - intros first w Hin. split.
      + apply Mws. exact (in_combine_r _ _ _ _ Hin).
      + intros s Hs. apply Hargs. apply in_combine_l in Hin.
        exact (group_args_in ap first s Hin Hs).
    - apply ag_notes. pose proof (ag_fresh_list (length groups) b1) as G1.
      rewrite F2 in G1. apply G1. apply ag_add; [ | nog_tac ].
      pose proof (ag_fresh a H) as G2. rewrite F1 in G2. exact G2. }
  destruct ws; [ exact Hd1 | ].
  apply ag_cond_alias; [ exact (made_nvn an M) | exact Hd1 ].
Qed.

Lemma ag_add_apply (env : traverse_env) (id : code_id) (cl cw : node)
    (b : bool) (a : acc) :
  ~ nvn cl -> all_good a -> all_good (add_apply env id cl cw b a).
Proof.
  intros Hc H. unfold add_apply. destruct b.
  - pose proof (ag_fresh a H) as G1. pose proof (W10Sh.fresh_made a) as M1.
    destruct (fresh a) as [n1 a1] eqn:E1. cbn [snd fst] in G1, M1.
    pose proof (ag_fresh a1 G1) as G2. pose proof (W10Sh.fresh_made a1) as M2.
    destruct (fresh a1) as [n2 a2] eqn:E2. cbn [snd fst] in G2, M2.
    apply ag_push_apply; [ apply ag_add; [ exact G2 | ] | ];
      [ | exact (made_nvn n1 M1) ].
    intros g [<- | [<- | []]]; cbn [good];
      [ exact Hc | exact (made_nvn n2 M2) ].
  - apply ag_push_apply; [ exact H | exact Hc ].
Qed.

Lemma ag_call_kind (env : traverse_env) (ap : apply_expr) (exn : node)
    (ret : list node) (a : acc) :
  nv_simple NV (ap_callee ap) = false ->
  (∀ s, s ∈ ap_args ap -> nv_simple NV s = false) ->
  all_good a -> all_good (traverse_call_kind env ap exn ret a).
Proof.
  intros Hc Hargs H. unfold traverse_call_kind.
  pose proof (simple_nvn _ Hc) as Hcl.
  set (b := note_simple (ap_callee ap) a).
  assert (Hb : all_good b) by (apply ag_note; exact H).
  destruct (ap_call_kind ap) as [id | | o].
  - pose proof (ag_known_widget env ap ret exn b Hargs Hb) as Hw.
    destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd] in Hw.
    assert (Hc1 : all_good (add_fact (Fact_accessor cw
                    (Field_call_witness Known_arity_code_pointer)
                    (node_of_simple (ap_callee ap))) c))
      by (apply ag_add; [ exact Hw | intros g [<- | []]; cbn [good];
                                      exact Hcl ]).
    destruct (env_should_preserve_direct_calls env);
      try destruct (negb _);
      first [ exact Hc1
            | apply ag_add_apply; [ exact Hcl | exact Hc1 ] ].
  - pose proof (ag_unknown_widget env ap ret exn b Hargs Hb) as Hw.
    destruct (make_unknown_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd] in Hw.
    apply ag_add; [ exact Hw | intros g [<- | []]; cbn [good]; exact Hcl ].
  - pose proof (ag_known_widget env ap ret exn b Hargs Hb) as Hw.
    destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd] in Hw.
    apply ag_add; [ exact Hw | intros g [<- | []]; cbn [good]; exact Hcl ].
Qed.

Lemma ag_traverse_apply (conts : finite_map (list variable))
    (env : traverse_env) (ap : apply_expr) (a : acc) :
  env_ok conts env -> kinded_apply NV conts ap = true ->
  all_good a -> all_good (traverse_apply env ap a).
Proof.
  intros Henv Hk H. unfold kinded_apply in Hk.
  apply andb_true_iff in Hk as [Hk Hex].
  apply andb_true_iff in Hk as [Hc Hargs].
  apply negb_true_iff in Hc. rewrite forallb_forall in Hargs.
  assert (Hargs' : ∀ s, s ∈ ap_args ap -> nv_simple NV s = false)
    by (intros s Hs; apply negb_true_iff; exact (Hargs s Hs)).
  unfold traverse_apply.
  pose proof (ag_find_cont env (ap_continuation ap)
                (length (unarize (ap_return_arity ap))) a H) as Hb.
  destruct (find_cont env (ap_continuation ap) _ a) as [rs b] eqn:K1.
  cbn [snd] in Hb.
  pose proof (ag_find_cont env (ap_exn_continuation ap)
                (Datatypes.S (length (ap_exn_extra_args ap))) b Hb) as Hc'.
  assert (Hps : match lookup (ap_exn_continuation ap) conts with
                | Some ps =>
                  fst (find_cont env (ap_exn_continuation ap)
                         (Datatypes.S (length (ap_exn_extra_args ap))) b)
                  = map Node_variable ps
                | None => True
                end).
  { destruct (lookup (ap_exn_continuation ap) conts) as [ps | ] eqn:L;
      [ | exact I ].
    exact (find_cont_found conts env _ _ b ps Henv L). }
  destruct (find_cont env (ap_exn_continuation ap) _ b) as [eps c] eqn:K2.
  cbn [snd fst] in Hc', Hps.
  destruct eps as [ | p rest].
  - destruct (fresh c) as [x d] eqn:E.
    apply (ag_call_kind env ap); [ exact Hc | exact Hargs' | ].
    pose proof (ag_fresh c Hc') as G0. rewrite E in G0. exact G0.
  - apply (ag_call_kind env ap); [ exact Hc | exact Hargs' | ].
    apply ag_add; [ apply ag_notes; exact Hc' | ].
    intros g Hg. apply in_map_iff in Hg as ([p' s] & <- & Hin). cbn [good].
    intros Hs.
    destruct (lookup (ap_exn_continuation ap) conts) as [ps | ] eqn:L.
    + destruct ps as [ | p0 ps]; [ discriminate Hps | ].
      cbn [map] in Hps. injection Hps as Ep Erest. subst rest.
      exact (args_to_params_in ps _ p' s Hex Hin Hs).
    + apply nvn_simple in Hs. rewrite forallb_forall in Hex.
      apply in_combine_r in Hin. specialize (Hex s Hin).
      rewrite Hs in Hex. discriminate Hex.
Qed.

Lemma ag_apply_cont_deps (conts : finite_map (list variable))
    (env : traverse_env) (ac : apply_cont) (a : acc) :
  env_ok conts env -> kinded_apply_cont NV conts ac = true ->
  all_good a -> all_good (apply_cont_deps env ac a).
Proof.
  intros Henv Hk H. unfold apply_cont_deps.
  pose proof (ag_find_cont env (ac_continuation ac) (length (ac_args ac)) a
                H) as Hb.
  assert (Hps : match lookup (ac_continuation ac) conts with
                | Some ps =>
                  fst (find_cont env (ac_continuation ac) (length (ac_args ac))
                         a)
                  = map Node_variable ps
                | None => True
                end).
  { destruct (lookup (ac_continuation ac) conts) as [ps | ] eqn:L;
      [ | exact I ].
    exact (find_cont_found conts env _ _ a ps Henv L). }
  destruct (find_cont env (ac_continuation ac) _ a) as [ps b] eqn:E.
  cbn [fst snd] in Hb, Hps.
  apply ag_add; [ apply ag_notes; exact Hb | ].
  intros g Hg. apply in_map_iff in Hg as ([p s] & <- & Hin). cbn [good].
  intros Hs. unfold kinded_apply_cont in Hk.
  destruct (lookup (ac_continuation ac) conts) as [params | ] eqn:L.
  - subst ps. exact (args_to_params_in params _ p s Hk Hin Hs).
  - apply nvn_simple in Hs. rewrite forallb_forall in Hk.
    apply in_combine_r in Hin. specialize (Hk s Hin). rewrite Hs in Hk.
    discriminate Hk.
Qed.

Lemma ag_traverse_switch (conts : finite_map (list variable))
    (env : traverse_env) (s : simple) (arms : list (Z * apply_cont))
    (a : acc) :
  env_ok conts env ->
  forallb (fun '(_, ac) => kinded_apply_cont NV conts ac) arms = true ->
  all_good a -> all_good (traverse_switch env s arms a).
Proof.
  intros Henv Hk H. unfold traverse_switch.
  assert (Hc : ∀ k ac, (k, ac) ∈ Keyed.compact Z.eqb arms ->
                 kinded_apply_cont NV conts ac = true).
  { intros k ac Hin. apply (keyed_in_compact Z.eqb Z.eqb_eq) in Hin.
    apply (keyed_lookup_in Z.eqb Z.eqb_eq) in Hin.
    rewrite forallb_forall in Hk. exact (Hk _ Hin). }
  generalize (cond_any_usage env s a) (ag_cond_any_usage env s a H).
  induction (Keyed.compact Z.eqb arms) as [ | [k ac] l IH]; intros b Hb;
    [ exact Hb | ].
  cbn [List.fold_left]. apply IH.
  - intros k' ac' Hin. apply (Hc k'). right. exact Hin.
  - apply (ag_apply_cont_deps conts); [ exact Henv | | exact Hb ].
    apply (Hc k). left. reflexivity.
Qed.

Lemma ag_exn_handler (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  all_good a -> all_good (exn_handler_deps env h a).
Proof.
  intros H. unfold exn_handler_deps. destruct h as [[ | p rest] md hb];
    [ exact H | ].
  destruct (hm_is_exn_handler md); [ | exact H ].
  apply ag_cond_any_usage. apply ag_add; [ exact H | nog_tac ].
Qed.

(* ======================================================================== *)
(* The traversal                                                            *)
(* ======================================================================== *)

Lemma env_conts_add_rec_conts (env : traverse_env)
    (handlers : list (continuation * continuation_handler)) :
  FlambdaReaperTraversal.env_conts (add_rec_conts env handlers)
  = map (fun '(k, h) => (k, handler_params h)) handlers
    ++ FlambdaReaperTraversal.env_conts env.
Proof.
  induction handlers as [ | [k h] handlers IH]; [ reflexivity | ].
  cbn [add_rec_conts fold_right map app]. cbn [add_cont
    FlambdaReaperTraversal.env_conts]. f_equal. exact IH.
Qed.

Lemma set_closures_add_rec_conts (env : traverse_env)
    (handlers : list (continuation * continuation_handler)) (x : variable) :
  set_closures_of (add_rec_conts env handlers) x = set_closures_of env x.
Proof.
  induction handlers as [ | [k h] handlers IH]; [ reflexivity | ].
  exact IH.
Qed.

Lemma lookup_handlers (handlers : list (continuation * continuation_handler))
    (k : continuation) :
  lookup k (map (fun '(k0, h) => (k0, handler_params h)) handlers)
  = match lookup k (map (fun '(k0, h) => (k0, handler_vars h)) handlers) with
    | Some ps => Some (map Node_variable ps)
    | None => None
    end.
Proof.
  induction handlers as [ | [k0 h] handlers IH]; [ reflexivity | ].
  cbn [map]. rewrite !lookup_cons. destruct (Pos.eqb k k0); [ | exact IH ].
  destruct h as [params md hb]. reflexivity.
Qed.

Lemma ag_fold_handlers (env : traverse_env)
    (hs : list (continuation * continuation_handler)) :
  (∀ k h, (k, h) ∈ hs -> ∀ a, all_good a ->
     all_good (traverse_handler env h a)) ->
  ∀ a, all_good a ->
    all_good (List.fold_left (fun a '(_, h) => traverse_handler env h a)
                hs a).
Proof.
  intros Hstep. induction hs as [ | [k h] hs IH]; intros a H; [ exact H | ].
  cbn [List.fold_left]. apply IH;
    [ intros k' h' Hin; apply (Hstep k' h'); right; exact Hin | ].
  exact (Hstep k h (or_introl eq_refl) a H).
Qed.

Lemma shape_traverse :
  (∀ e, plain_expr e = true -> ∀ conts, kinded_expr NV conts e = true ->
     ∀ env a, env_ok conts env -> all_good a -> all_good (traverse env e a))
  ∧ (∀ h, plain_handler h = true -> ∀ conts,
       kinded_handler NV conts h = true -> ∀ env a, env_ok conts env ->
       all_good a -> all_good (traverse_handler env h a)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> ∀ conts,
              kinded_expr NV conts e = true -> ∀ env a, env_ok conts env ->
              all_good a -> all_good (traverse env e a))
           (fun h => plain_handler h = true -> ∀ conts,
              kinded_handler NV conts h = true -> ∀ env a,
              env_ok conts env -> all_good a ->
              all_good (traverse_handler env h a))).
  - intros x kind d body IH Hp conts Hk env a Henv H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [_ Hb].
    cbn [kinded_expr] in Hk. apply andb_true_iff in Hk as [Hkd Hkb].
    cbn [traverse].
    exact (IH Hb conts Hkb env _ Henv
             (ag_traverse_named conts env x d a Henv Hkd H)).
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp conts Hk env a Henv H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [kinded_expr] in Hk. apply andb_true_iff in Hk as [Hkh Hkb].
    cbn [traverse].
    assert (Henv' : env_ok ((k, handler_vars h) :: conts)
                      (add_cont env k (handler_params h))).
    { split.
      - intros k' params L. rewrite lookup_cons in L.
        cbn [add_cont FlambdaReaperTraversal.env_conts].
        rewrite lookup_cons. destruct (Pos.eqb k' k);
          [ | exact (proj1 Henv k' params L) ].
        injection L as <-. destruct h as [params md hb]. reflexivity.
      - exact (proj2 Henv). }
    apply (IH Hb _ Hkb _ _ Henv').
    apply ag_exn_handler. exact (IHh Hh conts Hkh env a Henv H).
  - intros handlers body IHh IH Hp conts Hk env a Henv H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [kinded_expr] in Hk. apply andb_true_iff in Hk as [Hkhs Hkb].
    rewrite forallb_forall in Hhs, Hkhs.
    cbn [traverse].
    set (conts' := map (fun '(k, h) => (k, handler_vars h)) handlers ++ conts)
      in *.
    set (env' := add_rec_conts env handlers).
    assert (Henv' : env_ok conts' env').
    { split.
      - intros k' params L. unfold conts' in L. rewrite lookup_app in L.
        unfold env'. rewrite env_conts_add_rec_conts, lookup_app,
          lookup_handlers.
        destruct (lookup k' (map (fun '(k0, h) => (k0, handler_vars h))
                               handlers)) as [ps | ].
        + injection L as <-. reflexivity.
        + exact (proj1 Henv k' params L).
      - intros x f y L. unfold env' in L.
        rewrite set_closures_add_rec_conts in L. exact (proj2 Henv x f y L). }
    apply (IH Hb _ Hkb _ _ Henv').
    apply ag_fold_handlers; [ | exact H ].
    intros k h Hin a0 H0.
    exact (IHh k h Hin (Hhs _ Hin) conts' (Hkhs _ Hin) env' a0 Henv' H0).
  - intros ap _ conts Hk env a Henv H. cbn [traverse].
    cbn [kinded_expr] in Hk.
    exact (ag_traverse_apply conts env ap a Henv Hk H).
  - intros ac _ conts Hk env a Henv H. cbn [traverse].
    cbn [kinded_expr] in Hk.
    exact (ag_apply_cont_deps conts env ac a Henv Hk H).
  - intros s arms _ conts Hk env a Henv H. cbn [traverse].
    cbn [kinded_expr] in Hk.
    exact (ag_traverse_switch conts env s arms a Henv Hk H).
  - intros _ conts _ env a _ H. exact H.
  - intros params md hb IH Hp conts Hk env a Henv H.
    cbn [plain_handler] in Hp. cbn [kinded_handler] in Hk.
    cbn [traverse_handler]. exact (IH Hp conts Hk env a Henv H).
Qed.

(* ======================================================================== *)
(* The code                                                                 *)
(* ======================================================================== *)

Lemma code_id_nvn (id : code_id) : ~ nvn (Node_code_id id).
Proof. intros H. unfold nvn in H. cbn [nv_node] in H. discriminate H. Qed.

Lemma in_returns (rs : list node) (r : node) (i : nat) :
  (i, r) ∈ indexed rs -> r ∈ rs.
Proof. intros Hin. unfold indexed in Hin. exact (in_combine_r _ _ _ _ Hin).
Qed.

Lemma ag_known_witness (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  (∀ r, r ∈ rs -> W10Sh.is_made r) -> W10Sh.is_made x -> all_good a ->
  all_good (snd (create_known_arity_call_witness id ps rs x a)).
Proof.
  intros Hrs Hx H. unfold create_known_arity_call_witness.
  destruct (fresh a) as [w b] eqn:E. cbn [snd].
  apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0;
                  exact G0 | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg].
  - apply in_map_iff in Hg as ([i p] & <- & _). exact I.
  - apply in_app_or in Hg as [Hg | Hg].
    + apply in_map_iff in Hg as ([i r] & <- & Hin). cbn [good].
      exact (made_nvn r (Hrs r (in_returns rs r i Hin))).
    + destruct Hg as [<- | [<- | []]]; cbn [good];
        [ exact (made_nvn x Hx) | exact (code_id_nvn id) ].
Qed.

Lemma ag_tupled_witnesses (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  (∀ r, r ∈ rs -> W10Sh.is_made r) -> W10Sh.is_made x -> all_good a ->
  all_good (snd (create_unknown_arity_tupled_call_witnesses id ps rs x a)).
Proof.
  intros Hrs Hx H. unfold create_unknown_arity_tupled_call_witnesses.
  pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
  destruct (fresh a) as [w b] eqn:E1. cbn [snd] in G0.
  pose proof (W10Sh.fresh_made b) as Mu.
  destruct (fresh b) as [u c] eqn:E2. cbn [snd fst] in G0, Mu.
  destruct (fresh c) as [v d] eqn:E3. cbn [snd fst] in G0 |- *.
  apply ag_add; [ exact G0 | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg].
  - apply in_map_iff in Hg as ([i r] & <- & Hin). cbn [good].
    exact (made_nvn r (Hrs r (in_returns rs r i Hin))).
  - apply in_app_or in Hg as [Hg | Hg].
    + destruct Hg as [<- | [<- | [<- | []]]]; cbn [good];
        [ exact (made_nvn x Hx) | exact (code_id_nvn id) | exact I ].
    + apply in_app_or in Hg as [Hg | Hg].
      * apply in_map_iff in Hg as ([i p] & <- & _). cbn [good].
        exact (made_nvn u Mu).
      * destruct Hg as [<- | [<- | []]]; cbn [good];
          [ exact (made_nvn u Mu) | exact I ].
Qed.

Lemma ag_witness_deps (id : code_id) (rs : list node) (x : node) :
  (∀ r, r ∈ rs -> W10Sh.is_made r) -> W10Sh.is_made x ->
  ∀ (pw : list (list node * node)) (a : acc),
    (∀ first w, (first, w) ∈ pw -> W10Sh.is_made w) ->
    all_good a -> all_good (unknown_arity_witness_deps id rs x pw a).
Proof.
  intros Hrs Hx.
  induction pw as [ | [first w] rest IH]; intros a Hpw H; [ exact H | ].
  cbn [unknown_arity_witness_deps].
  set (b := add_facts _ a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_app_or in Hg as [Hg | Hg].
    - apply in_map_iff in Hg as ([i p] & <- & _). exact I.
    - destruct Hg as [<- | []]. cbn [good]. exact (code_id_nvn id). }
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | ].
    intros g [<- | Hg]; [ cbn [good]; exact (made_nvn x Hx) | ].
    apply in_map_iff in Hg as ([i r] & <- & Hin). cbn [good].
    exact (made_nvn r (Hrs r (in_returns rs r i Hin))).
  - pose proof (W10Sh.fresh_made b) as Mv.
    destruct (fresh b) as [v c] eqn:E. cbn [fst] in Mv. apply IH.
    + intros first' w' Hin. apply (Hpw first' w'). right. exact Hin.
    + apply ag_add; [ pose proof (ag_fresh b Hb) as G0; rewrite E in G0;
                      exact G0 | ].
      intros g [<- | [<- | []]]; cbn [good]; [ exact (made_nvn v Mv) | ].
      apply made_nvn. apply (Hpw f' nw). right. left. reflexivity.
Qed.

Lemma ag_unknown_witnesses (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  (∀ r, r ∈ rs -> W10Sh.is_made r) -> W10Sh.is_made x -> all_good a ->
  all_good (snd (create_unknown_arity_call_witnesses id t ar ps rs x a)).
Proof.
  intros Hrs Hx H. unfold create_unknown_arity_call_witnesses.
  destruct t; [ exact (ag_tupled_witnesses id ps rs x a Hrs Hx H) | ].
  unfold create_unknown_arity_non_tupled_call_witnesses.
  match goal with
  | |- context [fresh_list ?n a] =>
    pose proof (W10Sh.fresh_list_made n a) as Mws;
    pose proof (ag_fresh_list n a H) as G0;
    destruct (fresh_list n a) as [ws b] eqn:E
  end.
  cbn [snd fst] in Mws, G0 |- *.
  apply (ag_witness_deps id rs x Hrs Hx); [ | exact G0 ].
  intros first w Hin. apply Mws. exact (in_combine_r _ _ _ _ Hin).
Qed.

Lemma ag_prepare_code (id : code_id) (c : code) (a : acc) :
  all_good a -> all_good (prepare_code id c a).
Proof.
  intros H. unfold prepare_code.
  pose proof (ag_fresh_list (length (code_result_kinds c)) a H) as G1.
  pose proof (W10Sh.fresh_list_made (length (code_result_kinds c)) a) as M1.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs b1] eqn:E1.
  cbn [fst snd] in G1, M1.
  pose proof (ag_fresh b1 G1) as G2. pose proof (W10Sh.fresh_made b1) as M2.
  destruct (fresh b1) as [x b2] eqn:E2. cbn [fst snd] in G2, M2.
  pose proof (ag_fresh b2 G2) as G3. pose proof (W10Sh.fresh_made b2) as M3.
  destruct (fresh b2) as [m b3] eqn:E3. cbn [fst snd] in G3, M3.
  pose proof (ag_fresh_list (length (code_params_kinds c)) b3 G3) as G4.
  pose proof (W10Sh.fresh_list_made (length (code_params_kinds c)) b3) as M4.
  destruct (fresh_list (length (code_params_kinds c)) b3) as [ps b4] eqn:E4.
  cbn [fst snd] in G4, M4.
  pose proof (ag_known_witness id ps rs x b4 M1 M2 G4) as G5.
  pose proof (W10Sh.known_witness_facts id ps rs x b4) as (M5 & _ & _).
  destruct (create_known_arity_call_witness id ps rs x b4) as [k b5] eqn:E5.
  cbn [fst snd] in G5, M5.
  pose proof (W10Sh.unknown_witnesses_made id (code_is_tupled c)
                (code_params_arity c) ps rs x b5) as M6.
  pose proof (ag_unknown_witnesses id (code_is_tupled c) (code_params_arity c)
                ps rs x b5 M1 M2 G5) as G6.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
  cbn [fst snd] in G6, M6.
  apply ag_add_code_dep;
    [ apply ag_add; [ exact G6 | intros g [<- | []]; exact I ] | ].
  intros n Hn. unfold cd_nodes in Hn. cbn [cd_params cd_my_closure cd_return
    cd_exn cd_known_arity_call_witness cd_unknown_arity_call_witnesses] in Hn.
  apply in_app_or in Hn as [Hn | Hn]; [ exact (M4 n Hn) | ].
  destruct Hn as [<- | Hn]; [ exact M3 | ].
  apply in_app_or in Hn as [Hn | Hn]; [ exact (M1 n Hn) | ].
  destruct Hn as [<- | [<- | Hn]]; [ exact M2 | exact M5 | exact (M6 n Hn) ].
Qed.

Lemma ag_traverse_code (env : traverse_env) (id : code_id) (c : code)
    (a : acc) :
  plain_expr (code_body c) = true -> kinded_expr NV [] (code_body c) = true ->
  (∀ x f y, lookup f (set_closures_of env x) = Some y -> among y NV = false)
  -> all_good a -> all_good (traverse_code env id c a).
Proof.
  destruct c as [params mc ret exn md body].
  cbn [code_body traverse_code]. intros Hp Hk Hsc H.
  destruct (lookup id (acc_code_deps a)) as [cd | ] eqn:L; [ | exact H ].
  pose proof (proj2 (proj2 (proj2 H)) id cd L) as Hmade.
  apply (proj1 shape_traverse body Hp [] Hk (code_env env id ret exn cd) _).
  - split; [ intros k params' L'; discriminate L' | exact Hsc ].
  - apply ag_add; [ exact H | ].
    intros g [<- | Hg]; cbn [good].
    + intros E. exfalso. refine (made_nvn _ (Hmade (cd_my_closure cd) _) E).
      unfold cd_nodes. apply in_or_app. right. left. reflexivity.
    + apply in_map_iff in Hg as ([p arg] & <- & Hin). cbn [good].
      intros E. exfalso. refine (made_nvn arg (Hmade arg _) E).
      unfold cd_nodes. apply in_or_app. left.
      exact (in_combine_r _ _ _ _ Hin).
Qed.

Lemma ag_prepare_bindings (bs : list static_binding) :
  ∀ a, all_good a ->
    all_good (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros a H; [ exact H | ].
  cbn [List.fold_left]. apply IH.
  destruct b as [id c | id | s k]; cbn [prepare_binding]; try exact H.
  exact (ag_prepare_code id c a H).
Qed.

Lemma ag_traverse_bindings (env : traverse_env) (bs : list static_binding) :
  (∀ id c, Bind_code id c ∈ bs ->
     plain_expr (code_body c) = true
     ∧ kinded_expr NV [] (code_body c) = true) ->
  (∀ x f y, lookup f (set_closures_of env x) = Some y -> among y NV = false)
  -> ∀ a, all_good a ->
    all_good (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  intros Hpl Hsc. induction bs as [ | b bs IH]; intros a H; [ exact H | ].
  cbn [List.fold_left].
  apply IH; [ intros id c Hin; apply (Hpl id c); right; exact Hin | ].
  destruct b as [id c | id | s k]; cbn [traverse_binding]; try exact H.
  destruct (Hpl id c (or_introl eq_refl)) as [Hb Hk].
  exact (ag_traverse_code env id c a Hb Hk Hsc H).
Qed.

(* ======================================================================== *)
(* The delayed deps and the unit                                            *)
(* ======================================================================== *)

Lemma in_cd_known (cd : code_dep) :
  cd_known_arity_call_witness cd ∈ cd_nodes cd.
Proof.
  unfold cd_nodes. apply in_or_app. right. right. apply in_or_app. right.
  right. left. reflexivity.
Qed.

Lemma in_cd_unknown (cd : code_dep) (x : node) :
  x ∈ cd_unknown_arity_call_witnesses cd -> x ∈ cd_nodes cd.
Proof.
  intros Hx. unfold cd_nodes. apply in_or_app. right. right.
  apply in_or_app. right. right. right. exact Hx.
Qed.

Lemma apply_dep_facts_good (cds : finite_map code_dep) (d : apply_dep)
    (g : fact) :
  ~ nvn (ad_apply_closure d) ->
  (∀ id cd, lookup id cds = Some cd ->
     ∀ n, n ∈ cd_nodes cd -> W10Sh.is_made n) ->
  g ∈ apply_dep_facts cds d -> good g.
Proof.
  intros Hcl Hcds. unfold apply_dep_facts.
  destruct (lookup (ad_apply_code_id d) cds) as [cd | ] eqn:L.
  - pose proof (Hcds _ cd L) as Hmade.
    assert (Hk : ~ nvn (cd_known_arity_call_witness cd))
      by exact (made_nvn _ (Hmade _ (in_cd_known cd))).
    unfold alias_for_caller.
    destruct (ad_function_containing_apply_expr d) as [i | ];
      intros [<- | [<- | []]]; cbn [good]; intros E; exfalso;
      first [ exact (Hk E) | exact (Hcl E) ].
  - destruct (ad_function_containing_apply_expr d);
      intros [<- | [<- | []]]; exact I.
Qed.

Lemma ag_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  ~ nvn (cld_let_bound_name_of_the_closure d) ->
  (∀ id cd, lookup id cds = Some cd ->
     ∀ n, n ∈ cd_nodes cd -> W10Sh.is_made n) ->
  all_good a -> all_good (add_closure_dep cds d a).
Proof.
  intros Hcl Hcds H. unfold add_closure_dep.
  destruct (lookup (cld_closure_code_id d) cds) as [cd | ] eqn:L.
  - pose proof (Hcds _ cd L) as Hmade.
    apply ag_add; [ exact H | ]. intros g [<- | [<- | Hg]].
    + cbn [good]. intros E. exfalso. exact (Hcl E).
    + cbn [good]. exact (made_nvn _ (Hmade _ (in_cd_known cd))).
    + destruct (cd_unknown_arity_call_witnesses cd) as [ | w ws] eqn:Ew;
        [ destruct Hg | ].
      destruct Hg as [<- | []]. cbn [good]. apply made_nvn, Hmade.
      apply in_cd_unknown. rewrite Ew. left. reflexivity.
  - pose proof (W10Sh.fresh_made a) as M.
    destruct (fresh a) as [w b] eqn:E. cbn [fst] in M.
    apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0;
                    exact G0 | ].
    intros g [<- | [<- | [<- | [<- | []]]]]; cbn [good];
      [ exact I | exact (made_nvn w M) | exact (made_nvn w M) | exact Hcl ].
Qed.

Lemma ag_fold_closure_deps (cds : finite_map code_dep)
    (l : list closure_dep) :
  (∀ d, d ∈ l -> ~ nvn (cld_let_bound_name_of_the_closure d)) ->
  (∀ id cd, lookup id cds = Some cd ->
     ∀ n, n ∈ cd_nodes cd -> W10Sh.is_made n) ->
  ∀ c, all_good c ->
    all_good (List.fold_left (fun a d => add_closure_dep cds d a) l c).
Proof.
  intros Hl Hcds. induction l as [ | d l IH]; intros c Hc; [ exact Hc | ].
  cbn [List.fold_left]. apply IH;
    [ intros d' Hd'; apply Hl; right; exact Hd' | ].
  apply ag_add_closure_dep; [ apply Hl; left; reflexivity | exact Hcds
                            | exact Hc ].
Qed.

Lemma ag_resolve (syms : list symbol) (a : acc) :
  all_good a -> all_good (resolve_delayed_deps syms a).
Proof.
  intros H. unfold resolve_delayed_deps.
  set (cds := acc_code_deps a).
  set (b := add_facts (flat_map (apply_dep_facts cds) (acc_apply_deps a)) a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_flat_map in Hg as (d & Hd & Hg).
    exact (apply_dep_facts_good _ _ _ (proj1 (proj2 H) d Hd)
             (proj2 (proj2 (proj2 H))) Hg). }
  apply ag_add; [ | nog_tac ].
  apply (ag_fold_closure_deps cds (acc_closure_deps b));
    [ | exact (proj2 (proj2 (proj2 H))) | exact Hb ].
  intros d Hd. exact (proj1 (proj2 (proj2 Hb)) d Hd).
Qed.

Lemma ag_start : all_good start_acc.
Proof.
  split; [ | split; [ | split ] ].
  - intros g Hg. cbn in Hg. destruct Hg as [<- | [<- | []]]; exact I.
  - intros d [].
  - intros d [].
  - intros id cd L. discriminate L.
Qed.

(* The traversal of a unit of the class whose code and term pass the
   check, with no handler in scope, gives good facts. *)
Lemma unit_good (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e : expr) :
  plain_unit e = true ->
  forallb (fun '(_, l) => forallb (fun '(_, y) => negb (among y NV)) l)
    (set_closures e) = true ->
  match e with
  | Let_static bindings body =>
    forallb
      (fun binding =>
         match binding with
         | Bind_code _ c => kinded_expr NV [] (code_body c)
         | Bind_deleted_code _ | Bind_symbol _ _ => true
         end)
      bindings
    && kinded_expr NV [] body
  | _ => kinded_expr NV [] e
  end = true ->
  all_good (unit_end (static_names symbols_of_binding e)
              (traverse (unit_env flag u e) e start_acc)).
Proof.
  intros Hpu Hsc Hk.
  assert (Hend : ∀ syms a, all_good a -> all_good (unit_end syms a)).
  { intros syms a H. unfold unit_end. apply ag_resolve.
    apply ag_add; [ exact H | intros g [<- | []]; exact I ]. }
  apply Hend.
  assert (Hsc' : ∀ x f y, lookup f (set_closures_of (unit_env flag u e) x)
                          = Some y -> among y NV = false).
  { intros x f y L. unfold set_closures_of in L.
    cbn [unit_env env_set_closures] in L.
    destruct (lookup x (set_closures e)) as [l | ] eqn:Lx;
      [ | discriminate L ].
    apply lookup_in in Lx. apply lookup_in in L.
    rewrite forallb_forall in Hsc. pose proof (Hsc _ Lx) as Hl.
    cbv beta iota in Hl. rewrite forallb_forall in Hl.
    pose proof (Hl _ L) as Hy. cbv beta iota in Hy.
    apply negb_true_iff in Hy. exact Hy. }
  assert (Henv : env_ok [] (unit_env flag u e))
    by (split; [ intros k ps L; discriminate L | exact Hsc' ]).
  destruct (plain_unit_cases e Hpu)
    as [(bs & body & -> & Hpb & _ & Hb) | Hplain].
  - cbv beta iota in Hk. apply andb_true_iff in Hk as [Hks Hkb].
    rewrite forallb_forall in Hks.
    cbn [traverse].
    rewrite (static_fold_id _ bs (plain_no_symbol bs Hpb)).
    apply (proj1 shape_traverse body Hb [] Hkb _ _ Henv).
    apply (ag_traverse_bindings _ bs); [ | exact Hsc' | ].
    + intros id c Hin. split.
      * rewrite forallb_forall in Hpb. exact (Hpb _ Hin).
      * exact (Hks _ Hin).
    + apply ag_prepare_bindings. exact ag_start.
  - assert (Hke : kinded_expr NV [] e = true)
      by (destruct e; try exact Hk; discriminate Hplain).
    exact (proj1 shape_traverse e Hplain [] Hke _ _ Henv ag_start).
Qed.

End Kinds.

Lemma isolated_of_good (NV : list variable) (L : list fact) :
  (∀ g, g ∈ L -> good NV g) -> nonvalue_isolated NV (facts_of_list L) = true.
Proof.
  intros H. unfold nonvalue_isolated.
  repeat (apply andb_true_iff; split); apply forallb_forall.
  - intros [[t f] b] Hin. apply fol_accessor in Hin. cbv beta iota.
    apply negb_true_iff. pose proof (H _ Hin) as K. cbn [good] in K.
    destruct (nv_node NV b) eqn:E; [ exfalso; exact (K E) | reflexivity ].
  - intros [[fr i] b] Hin. apply fol_argument in Hin. cbv beta iota.
    destruct (H _ Hin) as [K1 K2]. apply negb_true_iff, orb_false_iff.
    split; [ destruct (nv_node NV fr) eqn:E | destruct (nv_node NV b) eqn:E ];
      try reflexivity; exfalso; [ exact (K1 E) | exact (K2 E) ].
  - intros [t fr] Hin. apply fol_alias in Hin. cbv beta iota.
    pose proof (H _ Hin) as K. cbn [good] in K.
    destruct (nv_node NV fr) eqn:E; [ cbn [negb orb]; exact (K E)
                                    | reflexivity ].
  - intros [[c t] fr] Hin. apply fol_propagate in Hin. cbv beta iota.
    pose proof (H _ Hin) as K. cbn [good] in K.
    destruct (nv_node NV fr) eqn:E; [ cbn [negb orb]; exact (K E)
                                    | reflexivity ].
  - intros [[c t] fr] Hin. apply fol_alias_if_any_source in Hin.
    cbv beta iota. apply negb_true_iff. pose proof (H _ Hin) as K.
    cbn [good] in K.
    destruct (nv_node NV fr) eqn:E; [ exfalso; exact (K E) | reflexivity ].
  - intros [[b f] fr] Hin. apply fol_constructor in Hin. cbv beta iota.
    apply negb_true_iff. pose proof (H _ Hin) as K. cbn [good] in K.
    destruct (nv_node NV fr) eqn:E; [ exfalso; exact (K E) | reflexivity ].
Qed.

(* The traversal of every unit of the class that passes [kinded_unit]
   isolates the variables it binds at kind [Region] or [Rec_info]. *)
Theorem plain_isolated (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  plain_unit e = true -> kinded_unit e = true ->
  nonvalue_isolated (unit_nonvalue_vars e) (traverse_unit flag u e) = true.
Proof.
  intros Hpu Hk. unfold kinded_unit in Hk. cbv zeta in Hk.
  apply andb_true_iff in Hk as [Hsc Hk].
  rewrite (traverse_unit_eq flag u e).
  apply isolated_of_good.
  exact (proj1 (unit_good (unit_nonvalue_vars e) flag u e Hpu Hsc Hk)).
Qed.
